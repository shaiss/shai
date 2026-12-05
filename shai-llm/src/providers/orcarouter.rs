// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: OVH SAS

use crate::chat::{ChatClient, NoHooks};
use crate::provider::{EnvVar, LlmError, LlmProvider, LlmStream, ProviderInfo};
use async_trait::async_trait;
use futures::StreamExt;
use openai_dive::v1::resources::{
    chat::{ChatCompletionParameters, ChatCompletionResponse},
    model::{ListModelResponse, Model},
};
use reqwest;
use serde::Deserialize;

const ORCAROUTER_API_BASE: &str = "https://api.orcarouter.ai/v1";

/// True for OrcaRouter's free router and any model id ending in `-free` or `:free`.
///
/// Compared case-insensitively after trimming. Router aliases such as
/// `orcarouter/auto` are not treated as free here; they stay in the
/// model list and are skipped only when choosing a default.
pub(crate) fn is_free_model_id(id: &str) -> bool {
    let id = id.trim().to_ascii_lowercase();
    id == "orcarouter/free" || id.ends_with("-free") || id.ends_with(":free")
}

/// True when catalog pricing lists a prompt (input) price of zero.
///
/// Missing, null, boolean, or otherwise unparsable prompt prices are
/// not treated as free.
pub(crate) fn is_zero_prompt_price(prompt: Option<&serde_json::Value>) -> bool {
    let Some(value) = prompt else {
        return false;
    };
    match value {
        serde_json::Value::Number(number) => number.as_f64().is_some_and(|f| f == 0.0),
        serde_json::Value::String(text) => {
            let text = text.trim();
            !text.is_empty() && text.parse::<f64>().is_ok_and(|f| f == 0.0)
        }
        serde_json::Value::Null | serde_json::Value::Bool(_) => false,
        _ => false,
    }
}

/// True for OrcaRouter router aliases (`orcarouter/auto`,
/// `orcarouter/fusion`, `orcarouter/free`, and any other `orcarouter/*` id).
///
/// Compared case-insensitively after trimming. These stay visible in
/// `models()` (except the free ones) so a user can pick them, but they
/// must not become the implicit default.
pub(crate) fn is_orcarouter_router_alias(id: &str) -> bool {
    id.trim().to_ascii_lowercase().starts_with("orcarouter/")
}

/// OrcaRouter `/models` payload. Pricing is optional so a plain
/// OpenAI-shaped list still parses. A `pricing.prompt` of zero marks
/// a concrete model as free. Router aliases keep a listed zero
/// prompt price because they have no fixed per-token rate of their
/// own, so they stay in the list and remain selectable; the free
/// router is still dropped by id.
#[derive(Debug, Deserialize)]
struct OrcaRouterModelsResponse {
    #[serde(default = "list_object")]
    object: String,
    #[serde(default)]
    data: Vec<OrcaRouterCatalogModel>,
}

fn list_object() -> String {
    "list".to_string()
}

#[derive(Debug, Deserialize)]
struct OrcaRouterCatalogModel {
    id: String,
    #[serde(default)]
    created: Option<u32>,
    #[serde(default = "model_object")]
    object: String,
    #[serde(default = "owned_by_orcarouter")]
    owned_by: String,
    #[serde(default)]
    pricing: Option<OrcaRouterPricing>,
}

fn model_object() -> String {
    "model".to_string()
}

fn owned_by_orcarouter() -> String {
    "orcarouter".to_string()
}

#[derive(Debug, Default, Deserialize)]
struct OrcaRouterPricing {
    #[serde(default)]
    prompt: Option<serde_json::Value>,
}

impl OrcaRouterCatalogModel {
    fn is_free(&self) -> bool {
        is_free_model_id(&self.id)
            || (is_zero_prompt_price(self.pricing.as_ref().and_then(|p| p.prompt.as_ref()))
                && !is_orcarouter_router_alias(&self.id))
    }

    fn into_openai_model(self) -> Model {
        Model {
            id: self.id,
            created: self.created,
            object: self.object,
            owned_by: self.owned_by,
        }
    }
}

impl OrcaRouterModelsResponse {
    fn into_openai_models(self) -> ListModelResponse {
        ListModelResponse {
            object: self.object,
            data: self
                .data
                .into_iter()
                .map(OrcaRouterCatalogModel::into_openai_model)
                .collect(),
        }
    }
}

fn exclude_free_models(mut models: OrcaRouterModelsResponse) -> ListModelResponse {
    models.data.retain(|model| !model.is_free());
    models.into_openai_models()
}

fn first_concrete_paid_model(models: &ListModelResponse) -> Option<String> {
    models
        .data
        .iter()
        .map(|model| model.id.as_str())
        .find(|id| !is_orcarouter_router_alias(id))
        .map(str::to_string)
}

pub struct OrcaRouterProvider {
    /// Uses shai's ChatClient (not openai_dive's) so router-style
    /// finish_reason values such as "error" are handled instead of failing
    /// to parse.
    client: ChatClient,
    api_key: String,
    base_url: String,
    http_client: reqwest::Client,
}

impl OrcaRouterProvider {
    pub fn new(api_key: String) -> Self {
        let client = ChatClient::new(api_key.clone(), ORCAROUTER_API_BASE.to_string());
        Self {
            client,
            api_key,
            base_url: ORCAROUTER_API_BASE.to_string(),
            http_client: reqwest::Client::new(),
        }
    }

    /// Create an OrcaRouter provider from environment variables.
    /// Returns None if `ORCAROUTER_API_KEY` is unset, empty, or whitespace-only.
    /// A non-blank key is kept unchanged (not trimmed).
    pub fn from_env() -> Option<Self> {
        Self::from_env_key(std::env::var("ORCAROUTER_API_KEY").ok().as_deref())
    }

    fn from_env_key(api_key: Option<&str>) -> Option<Self> {
        api_key.and_then(|key| {
            if key.trim().is_empty() {
                None
            } else {
                Some(Self::new(key.to_string()))
            }
        })
    }

    async fn list_models(&self) -> Result<ListModelResponse, LlmError> {
        let url = format!("{}/models", self.base_url);

        let response = self
            .http_client
            .get(&url)
            .header("Authorization", format!("Bearer {}", self.api_key))
            .header("Content-Type", "application/json")
            .send()
            .await
            .map_err(|e| Box::new(e) as LlmError)?;

        if !response.status().is_success() {
            let status = response.status();
            let text = response
                .text()
                .await
                .unwrap_or_else(|_| "Unknown error".to_string());
            return Err(Box::new(std::io::Error::other(format!(
                "OrcaRouter API error {}: {}",
                status, text
            ))) as LlmError);
        }

        let models: OrcaRouterModelsResponse =
            response.json().await.map_err(|e| Box::new(e) as LlmError)?;
        Ok(exclude_free_models(models))
    }
}

#[async_trait]
impl LlmProvider for OrcaRouterProvider {
    async fn models(&self) -> Result<ListModelResponse, LlmError> {
        self.list_models().await
    }

    async fn default_model(&self) -> Result<String, LlmError> {
        let models = self.models().await?;
        first_concrete_paid_model(&models).ok_or_else(|| "no model available".into())
    }

    async fn chat(
        &self,
        request: ChatCompletionParameters,
    ) -> Result<ChatCompletionResponse, LlmError> {
        let response = self
            .client
            .chat_completion(&request, &NoHooks)
            .await
            .map_err(|e| Box::new(e) as LlmError)?;
        Ok(response)
    }

    async fn chat_stream(
        &self,
        mut request: ChatCompletionParameters,
    ) -> Result<LlmStream, LlmError> {
        request.stream = Some(true);

        let stream = self
            .client
            .chat_completion_stream(&request, NoHooks)
            .await
            .map_err(|e| Box::new(e) as LlmError)?;

        let converted_stream = stream.map(|result| result.map_err(|e| Box::new(e) as LlmError));

        Ok(Box::new(Box::pin(converted_stream)))
    }

    fn supports_functions(&self, model: String) -> bool {
        let _ = model;
        true
    }

    fn supports_structured_output(&self, model: String) -> bool {
        let _ = model;
        true
    }

    fn name(&self) -> &'static str {
        "orcarouter"
    }

    fn info() -> ProviderInfo {
        ProviderInfo {
            name: "orcarouter",
            display_name: "OrcaRouter (Multiple AI Providers)",
            env_vars: vec![EnvVar::required("ORCAROUTER_API_KEY", "OrcaRouter API key")],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use openai_dive::v1::resources::chat::{
        ChatCompletionParametersBuilder, ChatMessage, ChatMessageContent,
    };
    fn catalog_entry(id: &str, prompt: Option<serde_json::Value>) -> OrcaRouterCatalogModel {
        OrcaRouterCatalogModel {
            id: id.to_string(),
            created: Some(1),
            object: "model".to_string(),
            owned_by: "test".to_string(),
            pricing: prompt.map(|prompt| OrcaRouterPricing {
                prompt: Some(prompt),
            }),
        }
    }

    fn catalog(ids: &[&str]) -> OrcaRouterModelsResponse {
        OrcaRouterModelsResponse {
            object: "list".to_string(),
            data: ids
                .iter()
                .copied()
                .map(|id| catalog_entry(id, None))
                .collect(),
        }
    }

    fn ids_of(models: &ListModelResponse) -> Vec<&str> {
        models.data.iter().map(|m| m.id.as_str()).collect()
    }

    #[test]
    fn is_free_model_id_matches_the_free_router_and_free_suffix() {
        assert!(is_free_model_id("orcarouter/free"));
        assert!(is_free_model_id(" ORCAROUTER/FREE "));
        assert!(is_free_model_id("deepseek/deepseek-v4.1-flash-free"));
        assert!(is_free_model_id("glm-5.3-flash-free"));
        assert!(is_free_model_id("Qwen/Qwen3-Free"));
        assert!(is_free_model_id("openai/gpt-4o-mini:free"));
        assert!(is_free_model_id(" MODEL:FREE "));
        assert!(!is_free_model_id("orcarouter/auto"));
        assert!(!is_free_model_id("orcarouter/fusion"));
        assert!(!is_free_model_id("openai/gpt-4o-mini"));
        assert!(!is_free_model_id("anthropic/claude-sonnet-4.6"));
        assert!(!is_free_model_id("free"));
        assert!(!is_free_model_id("orcarouter/free-tier"));
        assert!(!is_free_model_id("openai/gpt-4o-mini:free-tier"));
    }

    #[test]
    fn is_zero_prompt_price_accepts_numeric_and_string_zeros_only() {
        assert!(is_zero_prompt_price(Some(&serde_json::json!(0))));
        assert!(is_zero_prompt_price(Some(&serde_json::json!(0.0))));
        assert!(is_zero_prompt_price(Some(&serde_json::Value::String(
            "0".into()
        ))));
        assert!(is_zero_prompt_price(Some(&serde_json::Value::String(
            "0.000000".into()
        ))));
        assert!(is_zero_prompt_price(Some(&serde_json::Value::String(
            " 0.0 ".into()
        ))));
        assert!(!is_zero_prompt_price(None));
        assert!(!is_zero_prompt_price(Some(&serde_json::json!(0.00000025))));
        assert!(!is_zero_prompt_price(Some(&serde_json::Value::String(
            "0.00000025".into()
        ))));
        assert!(!is_zero_prompt_price(Some(&serde_json::Value::String(
            "".into()
        ))));
        assert!(!is_zero_prompt_price(Some(&serde_json::Value::String(
            "free".into()
        ))));
        assert!(!is_zero_prompt_price(Some(&serde_json::Value::Null)));
        assert!(!is_zero_prompt_price(Some(&serde_json::json!(false))));
        assert!(!is_zero_prompt_price(Some(&serde_json::json!(true))));
    }

    #[test]
    fn is_orcarouter_router_alias_matches_any_orcarouter_slash_id() {
        assert!(is_orcarouter_router_alias("orcarouter/auto"));
        assert!(is_orcarouter_router_alias("orcarouter/fusion"));
        assert!(is_orcarouter_router_alias("orcarouter/fusion-flash"));
        assert!(is_orcarouter_router_alias("orcarouter/fusion-mini"));
        assert!(is_orcarouter_router_alias("orcarouter/free"));
        assert!(is_orcarouter_router_alias(" ORCAROUTER/AUTO "));
        assert!(!is_orcarouter_router_alias("openai/gpt-4o-mini"));
        assert!(!is_orcarouter_router_alias("anthropic/claude-sonnet-4.6"));
        assert!(!is_orcarouter_router_alias("orcarouter"));
        assert!(!is_orcarouter_router_alias(
            "deepseek/deepseek-v4.1-flash-free"
        ));
    }

    #[test]
    fn exclude_free_models_drops_free_ids_and_keeps_the_rest() {
        let filtered = exclude_free_models(catalog(&[
            "orcarouter/free",
            "deepseek/hy3-free",
            "anthropic/claude-sonnet-4.6",
            "orcarouter/auto",
            "openai/gpt-4o-mini",
        ]));
        assert_eq!(
            ids_of(&filtered),
            [
                "anthropic/claude-sonnet-4.6",
                "orcarouter/auto",
                "openai/gpt-4o-mini"
            ]
        );
    }

    #[test]
    fn exclude_free_models_drops_colon_free_ids_and_zero_prompt_prices() {
        let mut models = catalog(&[
            "openai/gpt-4o-mini:free",
            "anthropic/claude-sonnet-4.6",
            "openai/gpt-4o-mini",
            "orcarouter/auto",
        ]);
        models.data[2].pricing = Some(OrcaRouterPricing {
            prompt: Some(serde_json::json!("0")),
        });
        // A paid prompt price must stay, even next to a zero-priced sibling.
        models.data.push(catalog_entry(
            "google/gemini-2.5-flash",
            Some(serde_json::json!("0.00000025")),
        ));
        let filtered = exclude_free_models(models);
        assert_eq!(
            ids_of(&filtered),
            [
                "anthropic/claude-sonnet-4.6",
                "orcarouter/auto",
                "google/gemini-2.5-flash"
            ]
        );
    }

    #[test]
    fn exclude_free_models_keeps_zero_priced_router_aliases() {
        let mut models = catalog(&[
            "orcarouter/free",
            "orcarouter/auto",
            "orcarouter/fusion",
            "orcarouter/fusion-flash",
            "orcarouter/fusion-mini",
            "openai/gpt-4o-mini:free",
            "openai/gpt-4o-mini",
            "anthropic/claude-sonnet-4.6",
        ]);
        // Aliases often list a $0 prompt price because they have no fixed
        // per-token rate; that must not hide them from the picker.
        for model in models
            .data
            .iter_mut()
            .filter(|model| is_orcarouter_router_alias(&model.id))
        {
            model.pricing = Some(OrcaRouterPricing {
                prompt: Some(serde_json::json!(0)),
            });
        }
        // A concrete zero-priced model is still free and must be dropped.
        let zero_priced = models
            .data
            .iter_mut()
            .find(|model| model.id == "openai/gpt-4o-mini")
            .expect("concrete model");
        zero_priced.pricing = Some(OrcaRouterPricing {
            prompt: Some(serde_json::json!("0")),
        });
        let filtered = exclude_free_models(models);
        assert_eq!(
            ids_of(&filtered),
            [
                "orcarouter/auto",
                "orcarouter/fusion",
                "orcarouter/fusion-flash",
                "orcarouter/fusion-mini",
                "anthropic/claude-sonnet-4.6",
            ]
        );
        let default = first_concrete_paid_model(&filtered).expect("concrete paid default");
        assert_eq!(default, "anthropic/claude-sonnet-4.6");
        assert!(!is_orcarouter_router_alias(&default));
        assert!(!is_free_model_id(&default));
    }

    #[test]
    fn first_concrete_paid_model_errors_when_only_zero_priced_aliases_remain() {
        let mut models = catalog(&["orcarouter/auto", "orcarouter/fusion", "orcarouter/free"]);
        for model in &mut models.data {
            model.pricing = Some(OrcaRouterPricing {
                prompt: Some(serde_json::json!(0)),
            });
        }
        let filtered = exclude_free_models(models);
        assert_eq!(ids_of(&filtered), ["orcarouter/auto", "orcarouter/fusion"]);
        assert!(first_concrete_paid_model(&filtered).is_none());
    }

    #[test]
    fn from_env_key_treats_blank_or_whitespace_as_unset() {
        assert!(OrcaRouterProvider::from_env_key(None).is_none());
        assert!(OrcaRouterProvider::from_env_key(Some("")).is_none());
        assert!(OrcaRouterProvider::from_env_key(Some("   ")).is_none());
        assert!(OrcaRouterProvider::from_env_key(Some("\t\n")).is_none());
        let provider = OrcaRouterProvider::from_env_key(Some("test-key")).expect("set");
        assert_eq!(provider.api_key, "test-key");
        // Non-blank keys are kept unchanged, including surrounding spaces
        // that are not the entire value.
        let preserved = OrcaRouterProvider::from_env_key(Some("  test-key"))
            .expect("leading space is still a non-blank key");
        assert_eq!(preserved.api_key, "  test-key");
    }

    #[test]
    fn declared_key_is_orcarouter_api_key_not_orca_key() {
        let info = OrcaRouterProvider::info();
        assert_eq!(info.name, "orcarouter");
        assert_eq!(info.env_vars.len(), 1);
        assert_eq!(info.env_vars[0].name, "ORCAROUTER_API_KEY");
        assert!(info.env_vars[0].required);
        assert!(info.env_vars.iter().all(|var| var.name != "ORCA_KEY"));
    }

    fn models_body(ids: &[&str]) -> String {
        models_body_priced(&ids.iter().map(|id| (*id, None)).collect::<Vec<_>>())
    }

    fn models_body_priced(entries: &[(&str, Option<&str>)]) -> String {
        let data: Vec<String> = entries
            .iter()
            .map(|(id, prompt)| match prompt {
                Some(price) => format!(
                    r#"{{"id":"{id}","object":"model","created":1,"owned_by":"test","pricing":{{"prompt":{price},"completion":"0.000002"}}}}"#
                ),
                None => format!(
                    r#"{{"id":"{id}","object":"model","created":1,"owned_by":"test"}}"#
                ),
            })
            .collect();
        format!(r#"{{"object":"list","data":[{}]}}"#, data.join(","))
    }

    async fn provider_against(server: &mockito::Server) -> OrcaRouterProvider {
        let mut provider = OrcaRouterProvider::new("test-key".to_string());
        provider.base_url = server.url();
        provider.client = ChatClient::new("test-key".to_string(), server.url());
        provider
    }

    #[tokio::test]
    async fn models_omits_free_ids_from_the_catalog() {
        let mut server = mockito::Server::new_async().await;
        server
            .mock("GET", "/models")
            .with_status(200)
            .with_header("content-type", "application/json")
            .with_body(models_body(&[
                "orcarouter/free",
                "deepseek/deepseek-v4.1-flash-free",
                "anthropic/claude-sonnet-4.6",
                "orcarouter/auto",
            ]))
            .create_async()
            .await;

        let provider = provider_against(&server).await;
        let models = provider.models().await.expect("models");
        assert_eq!(
            ids_of(&models),
            ["anthropic/claude-sonnet-4.6", "orcarouter/auto"]
        );
    }

    #[tokio::test]
    async fn models_omits_colon_free_ids_and_zero_prompt_prices() {
        let mut server = mockito::Server::new_async().await;
        server
            .mock("GET", "/models")
            .with_status(200)
            .with_header("content-type", "application/json")
            .with_body(models_body_priced(&[
                ("openai/gpt-4o-mini:free", None),
                ("openai/gpt-4o-mini", Some("0")),
                ("google/gemini-2.5-flash", Some("0.00000025")),
                ("anthropic/claude-sonnet-4.6", Some("0.000003")),
                ("orcarouter/auto", None),
            ]))
            .create_async()
            .await;

        let provider = provider_against(&server).await;
        let models = provider.models().await.expect("models");
        assert_eq!(
            ids_of(&models),
            [
                "google/gemini-2.5-flash",
                "anthropic/claude-sonnet-4.6",
                "orcarouter/auto"
            ]
        );
        let default = provider.default_model().await.expect("default model");
        assert_eq!(default, "google/gemini-2.5-flash");
        assert!(!is_free_model_id(&default));
    }

    #[tokio::test]
    async fn models_keeps_zero_priced_router_aliases_and_default_skips_them() {
        let mut server = mockito::Server::new_async().await;
        server
            .mock("GET", "/models")
            .with_status(200)
            .with_header("content-type", "application/json")
            .with_body(models_body_priced(&[
                ("orcarouter/free", Some("0")),
                ("orcarouter/auto", Some("0")),
                ("orcarouter/fusion", Some("0")),
                ("openai/gpt-4o-mini:free", None),
                ("openai/gpt-4o-mini", Some("0")),
                ("anthropic/claude-sonnet-4.6", Some("0.000003")),
            ]))
            .create_async()
            .await;

        let provider = provider_against(&server).await;
        let models = provider.models().await.expect("models");
        assert_eq!(
            ids_of(&models),
            [
                "orcarouter/auto",
                "orcarouter/fusion",
                "anthropic/claude-sonnet-4.6"
            ]
        );
        let default = provider.default_model().await.expect("default model");
        assert_eq!(default, "anthropic/claude-sonnet-4.6");
        assert!(!is_orcarouter_router_alias(&default));
        assert!(!is_free_model_id(&default));
    }

    #[tokio::test]
    async fn default_model_errors_when_only_zero_priced_aliases_remain() {
        let mut server = mockito::Server::new_async().await;
        server
            .mock("GET", "/models")
            .with_status(200)
            .with_header("content-type", "application/json")
            .with_body(models_body_priced(&[
                ("orcarouter/free", Some("0")),
                ("orcarouter/auto", Some("0")),
                ("orcarouter/fusion", Some("0")),
            ]))
            .create_async()
            .await;

        let provider = provider_against(&server).await;
        let listed = provider.models().await.expect("models");
        assert_eq!(ids_of(&listed), ["orcarouter/auto", "orcarouter/fusion"]);
        let error = provider
            .default_model()
            .await
            .expect_err("aliases must not become the default")
            .to_string();
        assert!(error.contains("no model available"), "{error}");
    }

    #[tokio::test]
    async fn models_keeps_non_free_router_aliases() {
        let mut server = mockito::Server::new_async().await;
        server
            .mock("GET", "/models")
            .with_status(200)
            .with_header("content-type", "application/json")
            .with_body(models_body(&[
                "orcarouter/free",
                "orcarouter/fusion",
                "orcarouter/fusion-flash",
                "orcarouter/fusion-mini",
                "orcarouter/auto",
                "anthropic/claude-sonnet-4.6",
            ]))
            .create_async()
            .await;

        let provider = provider_against(&server).await;
        let models = provider.models().await.expect("models");
        assert_eq!(
            ids_of(&models),
            [
                "orcarouter/fusion",
                "orcarouter/fusion-flash",
                "orcarouter/fusion-mini",
                "orcarouter/auto",
                "anthropic/claude-sonnet-4.6",
            ]
        );
    }

    #[tokio::test]
    async fn default_model_skips_leading_free_ids() {
        let mut server = mockito::Server::new_async().await;
        server
            .mock("GET", "/models")
            .with_status(200)
            .with_header("content-type", "application/json")
            .with_body(models_body(&[
                "orcarouter/free",
                "glm-5.3-flash-free",
                "openai/gpt-4o-mini",
                "anthropic/claude-sonnet-4.6",
            ]))
            .create_async()
            .await;

        let provider = provider_against(&server).await;
        let default = provider.default_model().await.expect("default model");
        assert_eq!(default, "openai/gpt-4o-mini");
        assert!(!is_free_model_id(&default));
        assert!(!is_orcarouter_router_alias(&default));
    }

    #[tokio::test]
    async fn default_model_skips_router_aliases_and_picks_the_first_concrete_paid_model() {
        let mut server = mockito::Server::new_async().await;
        server
            .mock("GET", "/models")
            .with_status(200)
            .with_header("content-type", "application/json")
            .with_body(models_body(&[
                "orcarouter/free",
                "orcarouter/fusion",
                "orcarouter/fusion-flash",
                "orcarouter/fusion-mini",
                "orcarouter/auto",
                "openai/gpt-4o-mini",
                "anthropic/claude-sonnet-4.6",
            ]))
            .create_async()
            .await;

        let provider = provider_against(&server).await;
        let listed = provider.models().await.expect("models");
        assert_eq!(
            ids_of(&listed),
            [
                "orcarouter/fusion",
                "orcarouter/fusion-flash",
                "orcarouter/fusion-mini",
                "orcarouter/auto",
                "openai/gpt-4o-mini",
                "anthropic/claude-sonnet-4.6",
            ]
        );
        let default = provider.default_model().await.expect("default model");
        assert_eq!(default, "openai/gpt-4o-mini");
        assert!(!is_orcarouter_router_alias(&default));
        assert!(!is_free_model_id(&default));
    }

    #[tokio::test]
    async fn default_model_errors_when_only_free_models_are_listed() {
        let mut server = mockito::Server::new_async().await;
        server
            .mock("GET", "/models")
            .with_status(200)
            .with_header("content-type", "application/json")
            .with_body(models_body(&["orcarouter/free", "hy3-free"]))
            .create_async()
            .await;

        let provider = provider_against(&server).await;
        let error = provider
            .default_model()
            .await
            .expect_err("only free models should not yield a default")
            .to_string();
        assert!(error.contains("no model available"), "{error}");
    }

    #[tokio::test]
    async fn default_model_errors_when_only_router_aliases_remain() {
        let mut server = mockito::Server::new_async().await;
        server
            .mock("GET", "/models")
            .with_status(200)
            .with_header("content-type", "application/json")
            .with_body(models_body(&[
                "orcarouter/free",
                "orcarouter/fusion",
                "orcarouter/auto",
            ]))
            .create_async()
            .await;

        let provider = provider_against(&server).await;
        let listed = provider.models().await.expect("models");
        assert_eq!(ids_of(&listed), ["orcarouter/fusion", "orcarouter/auto"]);
        let error = provider
            .default_model()
            .await
            .expect_err("router aliases should not become the default")
            .to_string();
        assert!(error.contains("no model available"), "{error}");
    }

    #[tokio::test]
    async fn chat_reports_finish_reason_error_instead_of_parse_failure() {
        let body = r#"{"id":"gen-1","object":"chat.completion","created":1700000000,"model":"openai/gpt-4o-mini","choices":[{"index":0,"message":{"role":"assistant","content":""},"finish_reason":"error","error":{"code":"server_error","message":"Provider disconnected unexpectedly"}}]}"#;
        let mut server = mockito::Server::new_async().await;
        server
            .mock("POST", "/chat/completions")
            .with_status(200)
            .with_header("content-type", "application/json")
            .with_body(body)
            .create_async()
            .await;

        let provider = provider_against(&server).await;
        let request = ChatCompletionParametersBuilder::default()
            .model("openai/gpt-4o-mini")
            .messages(vec![ChatMessage::User {
                content: ChatMessageContent::Text("hello".into()),
                name: None,
            }])
            .build()
            .unwrap();
        let message = provider
            .chat(request)
            .await
            .expect_err("finish_reason error should be an error")
            .to_string();
        assert!(
            message.contains("Provider disconnected unexpectedly"),
            "{}",
            message
        );
        assert!(!message.contains("unknown variant"), "{}", message);
    }
}
