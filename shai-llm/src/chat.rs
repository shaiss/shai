/// Blatant COPY / PASTE from openai_dive to add hooks for json manipulation
///
// Flexible chat client with JSON manipulation hooks
use async_trait::async_trait;
use futures::{Stream, StreamExt};
use openai_dive::v1::{
    error::APIError,
    resources::{
        chat::{ChatCompletionChunkResponse, ChatCompletionParameters, ChatCompletionResponse},
        shared::FinishReason,
    },
};
use reqwest::{Method, RequestBuilder};
use reqwest_eventsource::{retry::Never, Event, EventSource, RequestBuilderExt};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;
use std::fmt;
use std::pin::Pin;
use std::time::Duration;

use crate::error::{retry_after_from_headers, RateLimitedError};

/// Error type for [`ChatClient`].
///
/// Wraps the upstream [`APIError`] while adding a [`RateLimitedError`] variant
/// that preserves the `Retry-After` hint, which `APIError` discards.
#[derive(Debug)]
pub enum ChatError {
    Api(APIError),
    RateLimited(RateLimitedError),
}

impl ChatError {
    /// Return the `Retry-After` delay if this error carries one.
    pub fn retry_after(&self) -> Option<std::time::Duration> {
        match self {
            ChatError::RateLimited(e) => e.retry_after,
            ChatError::Api(_) => None,
        }
    }
}

impl From<APIError> for ChatError {
    fn from(e: APIError) -> Self {
        ChatError::Api(e)
    }
}

impl fmt::Display for ChatError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ChatError::Api(e) => write!(f, "{}", e),
            ChatError::RateLimited(e) => write!(f, "{}", e),
        }
    }
}

impl std::error::Error for ChatError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            ChatError::Api(e) => Some(e),
            ChatError::RateLimited(e) => Some(e),
        }
    }
}

/// Normalize `finish_reason` values that openai_dive's [`FinishReason`] cannot
/// deserialize, so one unexpected value does not fail the whole response with
/// "unknown variant".
///
/// - A body (or SSE event) with a top-level `error` and no choices (OpenRouter
///   can return this with HTTP 200) becomes an error carrying the provider's
///   message and code.
/// - `"error"` (sent by OpenRouter when the upstream provider fails mid-generation)
///   becomes an error built from the choice's `error`, else the top-level `error`
///   (a `null` value counts as absent).
/// - In both cases the provider's numeric `code` picks the [`APIError`] variant
///   through [`classify_provider_status`]: 401 authentication, 402/403
///   permission, 404 not found, and every other numeric 4xx except 408 and 429
///   are not retried. 408, 429, 503, other 5xx, string codes, and a missing
///   code are an [`APIError::ServerError`] and stay retryable. This path has
///   no rate-limit variant, so 429 and 503 stay server errors here.
/// - Any other unknown value is mapped to [`FinishReason::Other`] and logged.
pub(crate) fn normalize_finish_reasons(json: &mut Value) -> Result<(), APIError> {
    let top_level_error = json.get("error").filter(|e| !e.is_null()).cloned();
    let has_choices = json
        .get("choices")
        .and_then(Value::as_array)
        .is_some_and(|c| !c.is_empty());
    if !has_choices {
        // OpenRouter: a 200 body (or SSE event) with only `error` and no choices.
        return match top_level_error {
            Some(error) => Err(provider_error("provider returned an error", &error)),
            None => Ok(()),
        };
    }
    let Some(choices) = json.get_mut("choices").and_then(Value::as_array_mut) else {
        return Ok(());
    };
    for choice in choices {
        let Some(reason) = choice.get("finish_reason").and_then(Value::as_str) else {
            continue;
        };
        if reason == "error" {
            let prefix = "provider returned finish_reason \"error\"";
            // `"error": null` on the choice must not hide a top-level error.
            let error = choice
                .get("error")
                .filter(|e| !e.is_null())
                .or(top_level_error.as_ref());
            return Err(match error {
                Some(error) => provider_error(prefix, error),
                None => APIError::ServerError(format!("{}: no error details in response", prefix)),
            });
        }
        if serde_json::from_value::<FinishReason>(Value::String(reason.to_string())).is_err() {
            tracing::warn!(
                target: "shai_llm::chat",
                "unknown finish_reason {:?}, treating it as \"OTHER\"",
                reason
            );
            choice["finish_reason"] = Value::String("OTHER".to_string());
        }
    }
    Ok(())
}

/// Classification of a numeric provider `code`.
///
/// Shared by the non-stream mapping ([`provider_error`]) and the SSE open
/// mapping ([`chat_error_from_provider_payload`]).
enum ProviderStatusClass {
    InvalidRequest,
    Authentication,
    Permission,
    NotFound,
    /// 408, 429, 503, and every other 5xx.
    Retryable,
}

fn classify_provider_status(status: u64) -> ProviderStatusClass {
    match status {
        401 => ProviderStatusClass::Authentication,
        402 | 403 => ProviderStatusClass::Permission,
        404 => ProviderStatusClass::NotFound,
        408 | 429 => ProviderStatusClass::Retryable,
        400..=499 => ProviderStatusClass::InvalidRequest,
        _ => ProviderStatusClass::Retryable,
    }
}

/// Map a provider error object to an [`APIError`], using its numeric `code`
/// (OpenRouter mirrors the HTTP status there) so deterministic client errors
/// are not retried.
///
/// 429 and 503 stay [`APIError::ServerError`]. [`APIError`] has no rate-limit
/// variant; that variant is still retryable in `LlmClient::chat`.
fn provider_error(prefix: &str, error: &Value) -> APIError {
    let message = format!("{}: {}", prefix, describe_provider_error(error));
    let Some(status) = error.get("code").and_then(Value::as_u64) else {
        return APIError::ServerError(message);
    };
    match classify_provider_status(status) {
        ProviderStatusClass::InvalidRequest => APIError::InvalidRequestError(message),
        ProviderStatusClass::Authentication => APIError::AuthenticationError(message),
        ProviderStatusClass::Permission => APIError::PermissionError(message),
        ProviderStatusClass::NotFound => APIError::NotFoundError(message),
        ProviderStatusClass::Retryable => APIError::ServerError(message),
    }
}

/// True when the payload is a top-level `error` with no non-empty `choices`
/// (OpenRouter may send this as the first SSE data event on HTTP 200).
fn is_error_only_payload(json: &Value) -> bool {
    let has_choices = json
        .get("choices")
        .and_then(Value::as_array)
        .is_some_and(|c| !c.is_empty());
    !has_choices && json.get("error").is_some_and(|e| !e.is_null())
}

/// Map a provider `error` object from an error-only SSE payload to [`ChatError`].
///
/// Uses [`classify_provider_status`]. Numeric 429 and 503 are
/// [`ChatError::RateLimited`]. Numeric 408 and other 5xx stay a retryable
/// [`APIError::ServerError`]. Every other numeric 4xx is a non-retryable
/// client error so the outer loop does not repeat the POST. String codes and
/// a missing code stay [`APIError::ServerError`].
fn chat_error_from_provider_payload(error: &Value) -> ChatError {
    let message = format!(
        "provider returned an error: {}",
        describe_provider_error(error)
    );
    let Some(status) = error.get("code").and_then(Value::as_u64) else {
        return ChatError::Api(APIError::ServerError(message));
    };
    match classify_provider_status(status) {
        ProviderStatusClass::InvalidRequest => {
            ChatError::Api(APIError::InvalidRequestError(message))
        }
        ProviderStatusClass::Authentication => {
            ChatError::Api(APIError::AuthenticationError(message))
        }
        ProviderStatusClass::Permission => ChatError::Api(APIError::PermissionError(message)),
        ProviderStatusClass::NotFound => ChatError::Api(APIError::NotFoundError(message)),
        ProviderStatusClass::Retryable => match status {
            429 | 503 => {
                ChatError::RateLimited(RateLimitedError::new(status as u16, None, message))
            }
            _ => ChatError::Api(APIError::ServerError(message)),
        },
    }
}

/// Render a provider error object (`{"code": .., "message": ..}`) or plain value.
fn describe_provider_error(error: &Value) -> String {
    let message = error.get("message").and_then(Value::as_str);
    let code = error.get("code").map(|c| match c {
        Value::String(s) => s.clone(),
        other => other.to_string(),
    });
    match (code, message) {
        (Some(code), Some(message)) => format!("{} ({})", message, code),
        (None, Some(message)) => message.to_string(),
        _ => error.to_string(),
    }
}

/// Trait for JSON manipulation hooks
#[async_trait]
pub trait JsonHooks: Send + Sync {
    /// Called before sending JSON to the API
    async fn before_send(&self, json: Value) -> Result<Value, APIError> {
        Ok(json) // Default: no modification
    }

    /// Called after receiving JSON from the API (non-streaming)
    async fn after_receive(&self, json: Value) -> Result<Value, APIError> {
        Ok(json) // Default: no modification
    }

    /// Called after receiving JSON from the API (streaming chunks)
    async fn after_receive_stream(&self, json: Value) -> Result<Value, APIError> {
        // Default: use the same logic as after_receive
        self.after_receive(json).await
    }
}

/// Default implementation with no hooks
pub struct NoHooks;

#[async_trait]
impl JsonHooks for NoHooks {}

fn timeout_from_secs_str(value: Option<&str>, default: Duration) -> Duration {
    value
        .and_then(|v| v.parse::<u64>().ok())
        .filter(|&secs| secs > 0)
        .map(Duration::from_secs)
        .unwrap_or(default)
}

/// Flexible chat client
#[derive(Clone)]
pub struct ChatClient {
    pub http_client: reqwest::Client,
    pub base_url: String,
    pub api_key: String,
    pub headers: Option<HashMap<String, String>>,
    pub organization: Option<String>,
    pub project: Option<String>,
}

impl std::fmt::Debug for ChatClient {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ChatClient")
            .field("http_client", &self.http_client)
            .field("base_url", &self.base_url)
            .field("api_key", &"***")
            .field("headers", &self.headers)
            .field("organization", &self.organization)
            .field("project", &self.project)
            .finish()
    }
}

/// One parsed SSE data event.
struct SseStep {
    item: Result<ChatCompletionChunkResponse, APIError>,
    /// Finish-reason failures and error-only provider payloads end the stream.
    /// JSON parse, hook, and chunk-deserialize failures do not.
    terminal: bool,
}

/// A parsed SSE payload, before the caller decides whether an error-only
/// provider body fails the open or is a terminal stream item.
enum ClassifiedSse {
    Step(SseStep),
    ErrorOnly {
        open_error: ChatError,
        item: APIError,
    },
}

/// Stream state after the HTTP open and the first data event, if any.
struct OpenedSse {
    event_source: EventSource,
    first: Option<SseStep>,
    /// Leading `[DONE]`, a terminal first event, or a transport failure
    /// before any further events. The stream must not read past `first`.
    finished: bool,
}

impl ChatClient {
    /// Default time to wait for TCP/TLS connect (override: `SHAI_LLM_CONNECT_TIMEOUT_SECS`).
    pub(crate) const DEFAULT_CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
    /// Default idle time allowed between successive body reads; each successful read
    /// resets the timer (override: `SHAI_LLM_READ_TIMEOUT_SECS`).
    pub(crate) const DEFAULT_READ_TIMEOUT: Duration = Duration::from_secs(300);

    /// Create a new chat client
    pub fn new(api_key: String, base_url: String) -> Self {
        Self {
            http_client: Self::build_http_client(),
            base_url,
            api_key,
            headers: None,
            organization: None,
            project: None,
        }
    }

    pub(crate) fn build_http_client_with(
        connect_timeout: Duration,
        read_timeout: Duration,
    ) -> reqwest::Client {
        reqwest::Client::builder()
            .connect_timeout(connect_timeout)
            .read_timeout(read_timeout)
            .build()
            .expect("failed to build HTTP client")
    }

    fn build_http_client() -> reqwest::Client {
        Self::build_http_client_with(
            Self::connect_timeout_from_env(),
            Self::read_timeout_from_env(),
        )
    }

    fn connect_timeout_from_env() -> Duration {
        Self::timeout_from_env(
            "SHAI_LLM_CONNECT_TIMEOUT_SECS",
            Self::DEFAULT_CONNECT_TIMEOUT,
        )
    }

    fn read_timeout_from_env() -> Duration {
        Self::timeout_from_env("SHAI_LLM_READ_TIMEOUT_SECS", Self::DEFAULT_READ_TIMEOUT)
    }

    fn timeout_from_env(var: &str, default: Duration) -> Duration {
        timeout_from_secs_str(std::env::var(var).ok().as_deref(), default)
    }

    /// Map a transport-layer failure to a [`ChatError`] that the retry layer can classify.
    pub(crate) fn chat_error_from_reqwest(error: reqwest::Error) -> ChatError {
        if error.is_timeout() || error.is_connect() {
            ChatError::Api(APIError::ServerError(format!("HTTP client error: {error}")))
        } else {
            ChatError::Api(APIError::ParseError(error.to_string()))
        }
    }

    fn api_error_from_eventsource(error: reqwest_eventsource::Error) -> APIError {
        match Self::chat_error_from_eventsource(error) {
            ChatError::Api(api_error) => api_error,
            ChatError::RateLimited(e) => APIError::StreamError(e.to_string()),
        }
    }

    fn chat_error_from_eventsource(error: reqwest_eventsource::Error) -> ChatError {
        match error {
            reqwest_eventsource::Error::Transport(err) => Self::chat_error_from_reqwest(err),
            other => ChatError::Api(APIError::StreamError(other.to_string())),
        }
    }

    /// Build a request with authentication headers
    fn build_request(&self, method: Method, path: &str, content_type: &str) -> RequestBuilder {
        let url = format!("{}{}", self.base_url, path);
        let mut request = self
            .http_client
            .request(method, &url)
            .header(reqwest::header::CONTENT_TYPE, content_type)
            .bearer_auth(&self.api_key);

        if let Some(headers) = &self.headers {
            for (key, value) in headers {
                request = request.header(key, value);
            }
        }

        if let Some(organization) = &self.organization {
            request = request.header("OpenAI-Organization", organization);
        }

        if let Some(project) = &self.project {
            request = request.header("OpenAI-Project", project);
        }

        request
    }

    /// Map an HTTP status to the corresponding [`ChatError`].
    ///
    /// `retry_after` must be read from the response headers before the body
    /// is consumed.
    fn error_from_status(
        status: reqwest::StatusCode,
        retry_after: Option<std::time::Duration>,
        error_text: String,
    ) -> ChatError {
        match status.as_u16() {
            400 => ChatError::Api(APIError::InvalidRequestError(error_text)),
            401 => ChatError::Api(APIError::AuthenticationError(error_text)),
            403 => ChatError::Api(APIError::PermissionError(error_text)),
            404 => ChatError::Api(APIError::NotFoundError(error_text)),
            429 | 503 => ChatError::RateLimited(RateLimitedError::new(
                status.as_u16(),
                retry_after,
                error_text,
            )),
            _ => ChatError::Api(APIError::UnknownError(status.as_u16(), error_text)),
        }
    }

    /// Check status code and handle errors.
    ///
    /// Rate-limiting responses (429/503) are surfaced as [`ChatError::RateLimited`]
    /// so the caller can honor the `Retry-After` header. The header must be read
    /// before the body is consumed.
    async fn check_status_code(
        result: Result<reqwest::Response, reqwest::Error>,
    ) -> Result<reqwest::Response, ChatError> {
        match result {
            Ok(response) => {
                if response.status().is_success() {
                    Ok(response)
                } else {
                    let status = response.status();
                    let retry_after = retry_after_from_headers(response.headers());
                    let error_text = response.text().await.unwrap_or_default();
                    Err(Self::error_from_status(status, retry_after, error_text))
                }
            }
            Err(error) => Err(Self::chat_error_from_reqwest(error)),
        }
    }

    /// Chat completion with JSON hooks
    pub async fn chat_completion<H: JsonHooks>(
        &self,
        parameters: &ChatCompletionParameters,
        hooks: &H,
    ) -> Result<ChatCompletionResponse, ChatError> {
        // Serialize to JSON and apply before_send hook
        let mut json =
            serde_json::to_value(parameters).map_err(|e| APIError::ParseError(e.to_string()))?;
        json = hooks.before_send(json).await?;

        // Send request
        let result = self
            .build_request(Method::POST, "/chat/completions", "application/json")
            .json(&json)
            .send()
            .await;

        let response = Self::check_status_code(result).await?;

        // Get response text and apply after_receive hook
        let response_text = response
            .text()
            .await
            .map_err(Self::chat_error_from_reqwest)?;

        let mut response_json: Value = serde_json::from_str(&response_text)
            .map_err(|e| APIError::ParseError(e.to_string()))?;

        response_json = hooks.after_receive(response_json).await?;
        normalize_finish_reasons(&mut response_json)?;

        // Deserialize the modified JSON
        let completion_response: ChatCompletionResponse = serde_json::from_value(response_json)
            .map_err(|e| APIError::ParseError(e.to_string()))?;

        Ok(completion_response)
    }

    fn recoverable(item: Result<ChatCompletionChunkResponse, APIError>) -> ClassifiedSse {
        ClassifiedSse::Step(SseStep {
            item,
            terminal: false,
        })
    }

    fn terminal_item(item: APIError) -> ClassifiedSse {
        ClassifiedSse::Step(SseStep {
            item: Err(item),
            terminal: true,
        })
    }

    /// Classify one SSE `data` payload.
    ///
    /// Only an error-only provider payload is [`ClassifiedSse::ErrorOnly`].
    /// The first such event fails the open so `LlmClient` can retry it.
    /// A later one is yielded once and the stream ends. `finish_reason`
    /// `"error"` is terminal too. Parse, hook, and deserialize failures are
    /// recoverable stream items.
    async fn classify_sse_data<H: JsonHooks>(data: String, hooks: &H) -> ClassifiedSse {
        let json = match serde_json::from_str::<Value>(&data) {
            Ok(json) => json,
            Err(e) => return Self::recoverable(Err(APIError::ParseError(e.to_string()))),
        };
        let mut modified_json = match hooks.after_receive_stream(json).await {
            Ok(json) => json,
            Err(error) => return Self::recoverable(Err(error)),
        };
        if is_error_only_payload(&modified_json) {
            let error = modified_json
                .get("error")
                .filter(|e| !e.is_null())
                .expect("is_error_only_payload implies a non-null error");
            return ClassifiedSse::ErrorOnly {
                open_error: chat_error_from_provider_payload(error),
                item: provider_error("provider returned an error", error),
            };
        }
        if let Err(error) = normalize_finish_reasons(&mut modified_json) {
            return Self::terminal_item(error);
        }
        match serde_json::from_value::<ChatCompletionChunkResponse>(modified_json) {
            Ok(chunk) => Self::recoverable(Ok(chunk)),
            Err(e) => Self::recoverable(Err(APIError::ParseError(e.to_string()))),
        }
    }

    /// Open an SSE chat stream and read through the first data event, if any.
    ///
    /// HTTP status and content-type failures still fail the open, as does an
    /// error-only first payload ([`ClassifiedSse::ErrorOnly`]). A leading
    /// `[DONE]` is an empty successful stream. Any other first event is an
    /// item: terminal ones end the stream, recoverable ones do not.
    async fn open_chat_sse_stream<H: JsonHooks>(
        &self,
        json: &Value,
        hooks: &H,
    ) -> Result<OpenedSse, ChatError> {
        let mut event_source = self
            .build_request(Method::POST, "/chat/completions", "application/json")
            .json(json)
            .eventsource()
            .map_err(|e| APIError::ParseError(e.to_string()))?;
        event_source.set_retry_policy(Box::new(Never));

        // Wait for the connection to be established before returning the
        // stream. A healthy connection emits `Event::Open` first; HTTP errors
        // (non-200 status, wrong content type) would otherwise only surface
        // as stream items, after the caller's retry loop has already accepted
        // the stream. Surfacing them here lets `LlmClient::chat_stream` retry
        // and honor `Retry-After` exactly like the non-streaming path.
        match event_source.next().await {
            Some(Ok(Event::Open)) => {}
            Some(Err(reqwest_eventsource::Error::InvalidStatusCode(status, response))) => {
                let retry_after = retry_after_from_headers(response.headers());
                let error_text = response.text().await.unwrap_or_default();
                return Err(Self::error_from_status(status, retry_after, error_text));
            }
            Some(Err(reqwest_eventsource::Error::InvalidContentType(content_type, response))) => {
                let error_text = response.text().await.unwrap_or_default();
                return Err(ChatError::Api(APIError::StreamError(format!(
                    "unexpected content-type {:?}: {}",
                    content_type, error_text
                ))));
            }
            Some(Err(e)) => return Err(Self::chat_error_from_eventsource(e)),
            Some(Ok(_)) => {
                return Err(ChatError::Api(APIError::StreamError(
                    "unexpected event before stream open".to_string(),
                )));
            }
            None => {
                return Err(ChatError::Api(APIError::StreamError(
                    "event stream closed before opening".to_string(),
                )));
            }
        }

        loop {
            match event_source.next().await {
                Some(Ok(Event::Open)) => continue,
                Some(Ok(Event::Message(message))) => {
                    if message.data == "[DONE]" {
                        return Ok(OpenedSse {
                            event_source,
                            first: None,
                            finished: true,
                        });
                    }
                    match Self::classify_sse_data(message.data, hooks).await {
                        ClassifiedSse::ErrorOnly { open_error, .. } => return Err(open_error),
                        ClassifiedSse::Step(step) => {
                            return Ok(OpenedSse {
                                finished: step.terminal,
                                first: Some(step),
                                event_source,
                            });
                        }
                    }
                }
                Some(Err(error)) => {
                    return Ok(OpenedSse {
                        event_source,
                        first: Some(SseStep {
                            item: Err(Self::api_error_from_eventsource(error)),
                            terminal: true,
                        }),
                        finished: true,
                    });
                }
                None => {
                    return Ok(OpenedSse {
                        event_source,
                        first: Some(SseStep {
                            item: Err(APIError::StreamError(
                                "event stream closed before first data event".to_string(),
                            )),
                            terminal: true,
                        }),
                        finished: true,
                    });
                }
            }
        }
    }

    /// `None` means `[DONE]`. Otherwise the step's `terminal` flag says
    /// whether the stream ends after this item.
    async fn process_sse_message<H: JsonHooks>(data: String, hooks: &H) -> Option<SseStep> {
        if data == "[DONE]" {
            return None;
        }
        Some(match Self::classify_sse_data(data, hooks).await {
            ClassifiedSse::Step(step) => step,
            ClassifiedSse::ErrorOnly { item, .. } => SseStep {
                item: Err(item),
                terminal: true,
            },
        })
    }

    /// Chat completion streaming with JSON hooks
    pub async fn chat_completion_stream<H: JsonHooks + 'static>(
        &self,
        parameters: &ChatCompletionParameters,
        hooks: H,
    ) -> Result<
        Pin<Box<dyn Stream<Item = Result<ChatCompletionChunkResponse, APIError>> + Send>>,
        ChatError,
    > {
        // Serialize to JSON and apply before_send hook
        let mut json =
            serde_json::to_value(parameters).map_err(|e| APIError::ParseError(e.to_string()))?;
        json = hooks.before_send(json).await?;

        let OpenedSse {
            mut event_source,
            first,
            finished,
        } = self.open_chat_sse_stream(&json, &hooks).await?;

        let stream = async_stream::stream! {
            if let Some(step) = first {
                yield step.item;
            }
            if finished {
                return;
            }
            while let Some(event) = event_source.next().await {
                match event {
                    Ok(Event::Open) => {}
                    Ok(Event::Message(message)) => {
                        match Self::process_sse_message(message.data, &hooks).await {
                            Some(step) => {
                                let terminal = step.terminal;
                                yield step.item;
                                if terminal {
                                    break;
                                }
                            }
                            None => break,
                        }
                    }
                    Err(e) => {
                        yield Err(Self::api_error_from_eventsource(e));
                        break;
                    }
                }
            }
        };

        Ok(Box::pin(stream))
    }
}

// Note: types are already imported above, no need to re-export

#[cfg(test)]
mod tests {
    use super::*;
    use openai_dive::v1::resources::chat::{
        ChatCompletionParametersBuilder, ChatMessage, ChatMessageContent,
    };

    fn sample_params() -> ChatCompletionParameters {
        ChatCompletionParametersBuilder::default()
            .model("test-model".to_string())
            .messages(vec![ChatMessage::User {
                content: ChatMessageContent::Text("hello".into()),
                name: None,
            }])
            .build()
            .expect("valid chat parameters")
    }

    #[tokio::test]
    async fn rate_limit_surfaces_retry_after() {
        let mut server = mockito::Server::new_async().await;
        server
            .mock("POST", "/chat/completions")
            .with_status(429)
            .with_header("retry-after", "2")
            .with_body(r#"{"error":"rate limited"}"#)
            .create_async()
            .await;

        let client = ChatClient::new("test-key".into(), server.url());
        let err = client
            .chat_completion(&sample_params(), &NoHooks)
            .await
            .expect_err("expected a rate-limit error");

        match err {
            ChatError::RateLimited(rate_limited) => {
                assert_eq!(rate_limited.status, 429);
                assert_eq!(
                    rate_limited.retry_after,
                    Some(std::time::Duration::from_secs(2))
                );
            }
            other => panic!("expected ChatError::RateLimited, got {:?}", other),
        }
    }

    #[tokio::test]
    async fn service_unavailable_surfaces_retry_after() {
        let mut server = mockito::Server::new_async().await;
        server
            .mock("POST", "/chat/completions")
            .with_status(503)
            .with_header("retry-after", "5")
            .with_body("unavailable")
            .create_async()
            .await;

        let client = ChatClient::new("test-key".into(), server.url());
        let err = client
            .chat_completion(&sample_params(), &NoHooks)
            .await
            .expect_err("expected a 503 error");

        assert_eq!(err.retry_after(), Some(std::time::Duration::from_secs(5)));
    }

    #[tokio::test]
    async fn auth_error_stays_api_variant() {
        let mut server = mockito::Server::new_async().await;
        server
            .mock("POST", "/chat/completions")
            .with_status(401)
            .with_body("unauthorized")
            .create_async()
            .await;

        let client = ChatClient::new("bad-key".into(), server.url());
        let err = client
            .chat_completion(&sample_params(), &NoHooks)
            .await
            .expect_err("expected an auth error");

        assert!(matches!(
            err,
            ChatError::Api(APIError::AuthenticationError(_))
        ));
        assert_eq!(err.retry_after(), None);
    }

    #[tokio::test]
    async fn stream_rate_limit_surfaces_retry_after() {
        let mut server = mockito::Server::new_async().await;
        server
            .mock("POST", "/chat/completions")
            .with_status(429)
            .with_header("retry-after", "2")
            .with_header("content-type", "application/json")
            .with_body(r#"{"error":"rate limited"}"#)
            .create_async()
            .await;

        let client = ChatClient::new("test-key".into(), server.url());
        let err = match client
            .chat_completion_stream(&sample_params(), NoHooks)
            .await
        {
            Err(err) => err,
            Ok(_) => panic!("expected a rate-limit error before the stream is returned"),
        };

        match err {
            ChatError::RateLimited(rate_limited) => {
                assert_eq!(rate_limited.status, 429);
                assert_eq!(
                    rate_limited.retry_after,
                    Some(std::time::Duration::from_secs(2))
                );
            }
            other => panic!("expected ChatError::RateLimited, got {:?}", other),
        }
    }

    #[tokio::test]
    async fn stream_auth_error_surfaces_before_stream() {
        let mut server = mockito::Server::new_async().await;
        server
            .mock("POST", "/chat/completions")
            .with_status(401)
            .with_header("content-type", "application/json")
            .with_body("unauthorized")
            .create_async()
            .await;

        let client = ChatClient::new("bad-key".into(), server.url());
        let err = match client
            .chat_completion_stream(&sample_params(), NoHooks)
            .await
        {
            Err(err) => err,
            Ok(_) => panic!("expected an auth error before the stream is returned"),
        };

        assert!(matches!(
            err,
            ChatError::Api(APIError::AuthenticationError(_))
        ));
    }

    const OPENROUTER_ERROR_CHUNK: &str = r#"{"id":"gen-1","object":"chat.completion.chunk","created":1700000000,"model":"openai/gpt-oss-120b","error":{"code":"server_error","message":"Provider disconnected unexpectedly"},"choices":[{"index":0,"delta":{"content":""},"finish_reason":"error"}]}"#;

    #[test]
    fn finish_reason_error_is_a_provider_error() {
        let mut json: Value = serde_json::from_str(OPENROUTER_ERROR_CHUNK).unwrap();
        let err = normalize_finish_reasons(&mut json).expect_err("error finish reason");
        match err {
            APIError::ServerError(message) => {
                assert!(message.contains("finish_reason \"error\""), "{}", message);
                assert!(message.contains("Provider disconnected unexpectedly"));
                assert!(message.contains("server_error"));
            }
            other => panic!("expected APIError::ServerError, got {:?}", other),
        }
    }

    #[test]
    fn finish_reason_error_prefers_choice_error_and_handles_missing_details() {
        let mut json = serde_json::json!({
            "choices": [{"index": 0, "finish_reason": "error",
                         "error": {"code": 502, "message": "upstream timeout"}}]
        });
        let message = normalize_finish_reasons(&mut json).unwrap_err().to_string();
        assert!(message.contains("upstream timeout (502)"), "{}", message);

        let mut bare = serde_json::json!({"choices": [{"index": 0, "finish_reason": "error"}]});
        let message = normalize_finish_reasons(&mut bare).unwrap_err().to_string();
        assert!(message.contains("no error details"), "{}", message);
    }

    #[test]
    fn unknown_finish_reason_deserializes_as_other() {
        let body = r#"{"id":"gen-2","object":"chat.completion","created":1700000000,"model":"m","choices":[{"index":0,"message":{"role":"assistant","content":"done"},"finish_reason":"some_new_reason"}]}"#;
        // Without normalization openai_dive rejects the value.
        assert!(serde_json::from_str::<ChatCompletionResponse>(body).is_err());

        let mut json: Value = serde_json::from_str(body).unwrap();
        normalize_finish_reasons(&mut json).expect("unknown reason is not an error");
        let response: ChatCompletionResponse = serde_json::from_value(json).unwrap();
        assert_eq!(response.choices[0].finish_reason, Some(FinishReason::Other));
    }

    #[test]
    fn known_and_null_finish_reasons_are_unchanged() {
        let mut json = serde_json::json!({
            "choices": [
                {"index": 0, "finish_reason": "stop"},
                {"index": 1, "finish_reason": "tool_calls"},
                {"index": 2, "finish_reason": null}
            ]
        });
        let before = json.clone();
        normalize_finish_reasons(&mut json).unwrap();
        assert_eq!(json, before);
    }

    #[tokio::test]
    async fn chat_completion_surfaces_finish_reason_error() {
        let body = r#"{"id":"gen-3","object":"chat.completion","created":1700000000,"model":"m","choices":[{"index":0,"message":{"role":"assistant","content":""},"finish_reason":"error","error":{"code":"server_error","message":"boom"}}]}"#;
        let mut server = mockito::Server::new_async().await;
        server
            .mock("POST", "/chat/completions")
            .with_status(200)
            .with_header("content-type", "application/json")
            .with_body(body)
            .create_async()
            .await;

        let client = ChatClient::new("test-key".into(), server.url());
        let err = client
            .chat_completion(&sample_params(), &NoHooks)
            .await
            .expect_err("finish_reason error should fail the call");
        match err {
            ChatError::Api(APIError::ServerError(message)) => {
                assert!(message.contains("boom (server_error)"), "{}", message)
            }
            other => panic!("expected ServerError, got {:?}", other),
        }
    }

    #[tokio::test]
    async fn stream_finish_reason_error_yields_provider_error() {
        let ok_chunk = r#"{"id":"gen-1","object":"chat.completion.chunk","created":1700000000,"model":"m","choices":[{"index":0,"delta":{"role":"assistant","content":"partial"},"finish_reason":null}]}"#;
        let body = format!(
            "data: {}\n\ndata: {}\n\ndata: [DONE]\n\n",
            ok_chunk, OPENROUTER_ERROR_CHUNK
        );
        let mut server = mockito::Server::new_async().await;
        server
            .mock("POST", "/chat/completions")
            .with_status(200)
            .with_header("content-type", "text/event-stream")
            .with_body(body)
            .create_async()
            .await;

        let client = ChatClient::new("test-key".into(), server.url());
        let mut stream = client
            .chat_completion_stream(&sample_params(), NoHooks)
            .await
            .expect("stream should open");

        let first = stream.next().await.expect("first item");
        assert!(first.is_ok(), "partial chunk should parse: {:?}", first);
        match stream.next().await.expect("second item") {
            Err(APIError::ServerError(message)) => {
                assert!(message.contains("Provider disconnected unexpectedly"))
            }
            other => panic!("expected ServerError, got {:?}", other),
        }
        assert!(stream.next().await.is_none(), "stream ends after the error");
    }

    /// Chunks that follow a mid-stream `finish_reason: "error"` must not be
    /// delivered, and the failure must not open a second POST.
    #[tokio::test]
    async fn stream_ends_after_mid_stream_finish_reason_error() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;

        let ok = |id: &str| {
            format!(
                r#"{{"id":"{id}","object":"chat.completion.chunk","created":1700000000,"model":"m","choices":[{{"index":0,"delta":{{"role":"assistant","content":"x"}},"finish_reason":null}}]}}"#
            )
        };
        let body = format!(
            "data: {}\n\ndata: {}\n\ndata: {}\n\ndata: {}\n\ndata: [DONE]\n\n",
            ok("gen-ok-1"),
            OPENROUTER_ERROR_CHUNK,
            ok("gen-ok-2"),
            ok("gen-ok-3"),
        );

        let mut server = mockito::Server::new_async().await;
        let posts = Arc::new(AtomicUsize::new(0));
        let posts_cb = posts.clone();
        let mock = server
            .mock("POST", "/chat/completions")
            .with_status(200)
            .with_header("content-type", "text/event-stream")
            .with_body_from_request(move |_| {
                posts_cb.fetch_add(1, Ordering::SeqCst);
                body.clone().into_bytes()
            })
            .expect(1)
            .create_async()
            .await;

        let client = ChatClient::new("test-key".into(), server.url());
        let mut stream = client
            .chat_completion_stream(&sample_params(), NoHooks)
            .await
            .expect("stream should open");

        let first = stream.next().await.expect("first item");
        let Ok(chunk) = first else {
            panic!("first chunk should be Ok, got {first:?}");
        };
        assert_eq!(chunk.id.as_deref(), Some("gen-ok-1"));

        match stream.next().await.expect("error item") {
            Err(APIError::ServerError(message)) => {
                assert!(
                    message.contains("Provider disconnected unexpectedly"),
                    "{message}"
                );
            }
            other => panic!("expected ServerError, got {other:?}"),
        }
        assert!(
            stream.next().await.is_none(),
            "stream must end after the mid-stream error"
        );
        assert_eq!(posts.load(Ordering::SeqCst), 1, "must not re-POST");
        mock.assert_async().await;
    }

    fn sse_chunk(id: &str) -> String {
        format!(
            r#"{{"id":"{id}","object":"chat.completion.chunk","created":1700000000,"model":"m","choices":[{{"index":0,"delta":{{"role":"assistant","content":"x"}},"finish_reason":null}}]}}"#
        )
    }

    async fn sse_posts(
        body: String,
    ) -> (
        mockito::ServerGuard,
        ChatClient,
        std::sync::Arc<std::sync::atomic::AtomicUsize>,
        mockito::Mock,
    ) {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;

        let mut server = mockito::Server::new_async().await;
        let posts = Arc::new(AtomicUsize::new(0));
        let posts_cb = posts.clone();
        let mock = server
            .mock("POST", "/chat/completions")
            .with_status(200)
            .with_header("content-type", "text/event-stream")
            .with_body_from_request(move |_| {
                posts_cb.fetch_add(1, Ordering::SeqCst);
                body.clone().into_bytes()
            })
            .expect(1)
            .create_async()
            .await;
        let client = ChatClient::new("test-key".into(), server.url());
        (server, client, posts, mock)
    }

    #[tokio::test]
    async fn leading_done_is_an_empty_stream() {
        use std::sync::atomic::Ordering;

        let (_server, client, posts, mock) = sse_posts("data: [DONE]\n\n".to_string()).await;
        let mut stream = client
            .chat_completion_stream(&sample_params(), NoHooks)
            .await
            .expect("leading [DONE] is a normal completion");
        assert!(stream.next().await.is_none(), "stream should be empty");
        assert_eq!(posts.load(Ordering::SeqCst), 1);
        mock.assert_async().await;
    }

    #[tokio::test]
    async fn mid_stream_parse_error_does_not_end_the_stream() {
        use std::sync::atomic::Ordering;

        let body = format!(
            "data: {}\n\ndata: not-json\n\ndata: {}\n\ndata: [DONE]\n\n",
            sse_chunk("gen-ok-1"),
            sse_chunk("gen-ok-2"),
        );
        let (_server, client, posts, mock) = sse_posts(body).await;
        let mut stream = client
            .chat_completion_stream(&sample_params(), NoHooks)
            .await
            .expect("stream should open");

        let first = stream.next().await.expect("first chunk");
        let Ok(chunk) = first else {
            panic!("expected Ok chunk, got {first:?}");
        };
        assert_eq!(chunk.id.as_deref(), Some("gen-ok-1"));

        match stream.next().await.expect("parse error") {
            Err(APIError::ParseError(_)) => {}
            other => panic!("expected ParseError, got {other:?}"),
        }

        let third = stream.next().await.expect("chunk after parse error");
        let Ok(chunk) = third else {
            panic!("parse error must not end the stream, got {third:?}");
        };
        assert_eq!(chunk.id.as_deref(), Some("gen-ok-2"));
        assert!(stream.next().await.is_none());
        assert_eq!(posts.load(Ordering::SeqCst), 1);
        mock.assert_async().await;
    }

    /// N3: a first event with `finish_reason: "error"` is a terminal stream
    /// item, not an open failure. #52 retries only an error-only payload
    /// (no choices). Later chunks in the same response are not delivered.
    #[tokio::test]
    async fn first_event_finish_reason_error_ends_the_stream() {
        use std::sync::atomic::Ordering;

        let body = format!(
            "data: {}\n\ndata: {}\n\ndata: {}\n\n",
            OPENROUTER_ERROR_CHUNK,
            sse_chunk("gen-ok-2"),
            sse_chunk("gen-ok-3"),
        );
        let (_server, client, posts, mock) = sse_posts(body).await;
        let mut stream = client
            .chat_completion_stream(&sample_params(), NoHooks)
            .await
            .expect("finish_reason error must not fail the open");

        match stream.next().await.expect("terminal error item") {
            Err(APIError::ServerError(message)) => {
                assert!(
                    message.contains("Provider disconnected unexpectedly"),
                    "{message}"
                );
            }
            other => panic!("expected ServerError, got {other:?}"),
        }
        assert!(
            stream.next().await.is_none(),
            "stream must end on the first-event finish_reason error"
        );
        assert_eq!(posts.load(Ordering::SeqCst), 1);
        mock.assert_async().await;
    }

    #[tokio::test]
    async fn stream_success_yields_chunks() {
        let chunk_json = r#"{"id":"chatcmpl-test","object":"chat.completion.chunk","created":1700000000,"model":"test-model","choices":[{"index":0,"delta":{"role":"assistant","content":"hi"},"finish_reason":null}]}"#;
        let body = format!("data: {}\n\ndata: [DONE]\n\n", chunk_json);

        let mut server = mockito::Server::new_async().await;
        server
            .mock("POST", "/chat/completions")
            .with_status(200)
            .with_header("content-type", "text/event-stream")
            .with_body(body)
            .create_async()
            .await;

        let client = ChatClient::new("test-key".into(), server.url());
        let mut stream = client
            .chat_completion_stream(&sample_params(), NoHooks)
            .await
            .expect("stream should open on a 200 response");

        let mut chunks = Vec::new();
        while let Some(item) = stream.next().await {
            chunks.push(item.expect("chunk should parse"));
        }

        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].id.as_deref(), Some("chatcmpl-test"));
        assert_eq!(chunks[0].choices.len(), 1);
    }

    #[tokio::test]
    async fn chat_completion_surfaces_error_only_200_body() {
        // OpenRouter: a provider failure after headers is a 200 whose body
        // holds only `error` and no `choices`.
        let body = r#"{"id":"gen-9","error":{"code":502,"message":"Provider returned error"}}"#;
        let mut server = mockito::Server::new_async().await;
        server
            .mock("POST", "/chat/completions")
            .with_status(200)
            .with_header("content-type", "application/json")
            .with_body(body)
            .create_async()
            .await;

        let client = ChatClient::new("test-key".into(), server.url());
        let err = client
            .chat_completion(&sample_params(), &NoHooks)
            .await
            .expect_err("error-only body should fail the call");
        match err {
            ChatError::Api(APIError::ServerError(message)) => {
                assert!(message.contains("Provider returned error"), "{}", message)
            }
            other => panic!("expected ServerError, got {:?}", other),
        }
    }

    #[tokio::test]
    async fn stream_error_only_first_event_fails_before_stream() {
        let body = "data: {\"error\":{\"code\":429,\"message\":\"Rate limit exceeded\"}}\n\ndata: [DONE]\n\n";
        let mut server = mockito::Server::new_async().await;
        server
            .mock("POST", "/chat/completions")
            .with_status(200)
            .with_header("content-type", "text/event-stream")
            .with_body(body)
            .create_async()
            .await;

        let client = ChatClient::new("test-key".into(), server.url());
        let err = match client
            .chat_completion_stream(&sample_params(), NoHooks)
            .await
        {
            Err(err) => err,
            Ok(_) => panic!("error-only first event should fail before returning the stream"),
        };
        match err {
            ChatError::RateLimited(rate_limited) => {
                assert_eq!(rate_limited.status, 429);
                assert!(rate_limited.message.contains("Rate limit exceeded"));
            }
            other => panic!("expected RateLimited, got {:?}", other),
        }
    }

    #[test]
    fn error_only_provider_payload_classifies_status_codes() {
        fn error_value(code: Option<serde_json::Value>) -> Value {
            let mut error = serde_json::json!({"message": "nope"});
            if let Some(code) = code {
                error["code"] = code;
            }
            error
        }
        fn sse(code: Option<serde_json::Value>) -> ChatError {
            chat_error_from_provider_payload(&error_value(code))
        }
        fn non_stream(code: Option<serde_json::Value>) -> APIError {
            provider_error("provider returned an error", &error_value(code))
        }

        for code in [400_u64, 415] {
            let code = Some(serde_json::json!(code));
            assert!(matches!(
                sse(code.clone()),
                ChatError::Api(APIError::InvalidRequestError(_))
            ));
            assert!(matches!(non_stream(code), APIError::InvalidRequestError(_)));
        }
        assert!(matches!(
            sse(Some(serde_json::json!(401))),
            ChatError::Api(APIError::AuthenticationError(_))
        ));
        assert!(matches!(
            non_stream(Some(serde_json::json!(401))),
            APIError::AuthenticationError(_)
        ));
        for code in [402_u64, 403] {
            let code = Some(serde_json::json!(code));
            assert!(matches!(
                sse(code.clone()),
                ChatError::Api(APIError::PermissionError(_))
            ));
            assert!(matches!(non_stream(code), APIError::PermissionError(_)));
        }
        assert!(matches!(
            sse(Some(serde_json::json!(404))),
            ChatError::Api(APIError::NotFoundError(_))
        ));
        assert!(matches!(
            non_stream(Some(serde_json::json!(404))),
            APIError::NotFoundError(_)
        ));
        assert!(matches!(
            sse(Some(serde_json::json!(408))),
            ChatError::Api(APIError::ServerError(_))
        ));
        assert!(matches!(
            non_stream(Some(serde_json::json!(408))),
            APIError::ServerError(_)
        ));
        match sse(Some(serde_json::json!(429))) {
            ChatError::RateLimited(rate_limited) => assert_eq!(rate_limited.status, 429),
            other => panic!("expected RateLimited, got {other:?}"),
        }
        assert!(matches!(
            non_stream(Some(serde_json::json!(429))),
            APIError::ServerError(_)
        ));
        assert!(matches!(
            sse(Some(serde_json::json!(500))),
            ChatError::Api(APIError::ServerError(_))
        ));
        assert!(matches!(
            non_stream(Some(serde_json::json!(500))),
            APIError::ServerError(_)
        ));
        match sse(Some(serde_json::json!(503))) {
            ChatError::RateLimited(rate_limited) => assert_eq!(rate_limited.status, 503),
            other => panic!("expected RateLimited, got {other:?}"),
        }
        assert!(matches!(
            non_stream(Some(serde_json::json!(503))),
            APIError::ServerError(_)
        ));
        assert!(matches!(
            sse(Some(serde_json::json!("server_error"))),
            ChatError::Api(APIError::ServerError(_))
        ));
        assert!(matches!(
            non_stream(Some(serde_json::json!("server_error"))),
            APIError::ServerError(_)
        ));
        assert!(matches!(
            sse(None),
            ChatError::Api(APIError::ServerError(_))
        ));
        assert!(matches!(non_stream(None), APIError::ServerError(_)));
    }

    #[test]
    fn error_only_payload_detection() {
        let err_only = serde_json::json!({"error": {"code": 429, "message": "nope"}});
        assert!(is_error_only_payload(&err_only));

        let with_choices = serde_json::json!({
            "error": {"code": 429, "message": "nope"},
            "choices": [{"index": 0, "delta": {"content": "x"}}]
        });
        assert!(!is_error_only_payload(&with_choices));
    }

    #[test]
    fn finish_reason_error_with_client_error_code_is_not_retryable() {
        let mut json = serde_json::json!({
            "error": {"code": 400, "message": "context_length_exceeded"},
            "choices": [{"index": 0, "finish_reason": "error"}]
        });
        let err = normalize_finish_reasons(&mut json).unwrap_err();
        assert!(matches!(err, APIError::InvalidRequestError(_)), "{:?}", err);

        let mut json = serde_json::json!({
            "choices": [{"index": 0, "finish_reason": "error",
                         "error": {"code": 402, "message": "insufficient credits"}}]
        });
        let err = normalize_finish_reasons(&mut json).unwrap_err();
        assert!(matches!(err, APIError::PermissionError(_)), "{:?}", err);
    }

    #[test]
    fn null_choice_error_falls_back_to_top_level_error() {
        let mut json = serde_json::json!({
            "error": {"code": 401, "message": "invalid key"},
            "choices": [{"index": 0, "finish_reason": "error", "error": null}]
        });
        let err = normalize_finish_reasons(&mut json).unwrap_err();
        match err {
            APIError::AuthenticationError(message) => {
                assert!(message.contains("invalid key (401)"), "{}", message);
            }
            other => panic!("expected APIError::AuthenticationError, got {:?}", other),
        }
    }

    #[test]
    fn provider_error_codes_401_and_404_map_to_non_retryable_variants() {
        let mut json = serde_json::json!({
            "choices": [{"index": 0, "finish_reason": "error",
                         "error": {"code": 401, "message": "invalid key"}}]
        });
        let err = normalize_finish_reasons(&mut json).unwrap_err();
        assert!(matches!(err, APIError::AuthenticationError(_)), "{:?}", err);

        let mut json = serde_json::json!({
            "choices": [{"index": 0, "finish_reason": "error",
                         "error": {"code": 404, "message": "model not found"}}]
        });
        let err = normalize_finish_reasons(&mut json).unwrap_err();
        assert!(matches!(err, APIError::NotFoundError(_)), "{:?}", err);

        // Error-only body (no choices) uses the same mapping.
        let mut json = serde_json::json!({"error": {"code": 404, "message": "no such model"}});
        let err = normalize_finish_reasons(&mut json).unwrap_err();
        assert!(matches!(err, APIError::NotFoundError(_)), "{:?}", err);

        let mut json = serde_json::json!({"error": {"code": 401, "message": "invalid key"}});
        let err = normalize_finish_reasons(&mut json).unwrap_err();
        assert!(matches!(err, APIError::AuthenticationError(_)), "{:?}", err);
    }

    #[test]
    fn timeout_from_secs_str_uses_default_and_parses_override() {
        assert_eq!(
            timeout_from_secs_str(None, Duration::from_secs(10)),
            Duration::from_secs(10)
        );
        assert_eq!(
            timeout_from_secs_str(Some("45"), Duration::from_secs(10)),
            Duration::from_secs(45)
        );
        assert_eq!(
            timeout_from_secs_str(Some("nope"), Duration::from_secs(10)),
            Duration::from_secs(10)
        );
        assert_eq!(
            timeout_from_secs_str(Some("0"), Duration::from_secs(10)),
            Duration::from_secs(10)
        );
    }

    fn test_chat_client(base_url: String, connect: Duration, read: Duration) -> ChatClient {
        ChatClient {
            http_client: ChatClient::build_http_client_with(connect, read),
            base_url,
            api_key: "test-key".into(),
            headers: None,
            organization: None,
            project: None,
        }
    }

    #[tokio::test]
    async fn chat_completion_connect_failure_is_server_error() {
        // Raw listener: need a refused connection; mockito always accepts.
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind");
        let addr = listener.local_addr().expect("local_addr");
        drop(listener);

        let client = test_chat_client(
            format!("http://{addr}"),
            Duration::from_millis(500),
            Duration::from_millis(500),
        );
        let err = client
            .chat_completion(&sample_params(), &NoHooks)
            .await
            .expect_err("expected connect error");
        assert!(
            matches!(err, ChatError::Api(APIError::ServerError(_))),
            "{err:?}"
        );
    }

    #[tokio::test]
    async fn chat_completion_errors_when_response_body_stalls() {
        use tokio::io::AsyncWriteExt;

        // Raw socket: mockito cannot pause mid-chunked body past a read timeout.
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind");
        let addr = listener.local_addr().expect("local_addr");
        let read_timeout = Duration::from_millis(120);
        let stall = Duration::from_millis(400);

        tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.expect("accept");
            drain_http_headers(&mut socket).await;
            socket
                .write_all(
                    b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nchunk\r\n",
                )
                .await
                .expect("write first chunk");
            tokio::time::sleep(stall).await;
            let _ = socket.write_all(b"0\r\n\r\n").await;
        });

        let client = test_chat_client(
            format!("http://{addr}"),
            Duration::from_millis(500),
            read_timeout,
        );
        let err = client
            .chat_completion(&sample_params(), &NoHooks)
            .await
            .expect_err("expected read stall timeout");
        assert!(
            matches!(err, ChatError::Api(APIError::ServerError(_))),
            "{err:?}"
        );
    }

    #[tokio::test]
    async fn read_timeout_allows_active_trickle_past_idle_budget() {
        use tokio::io::AsyncWriteExt;

        // Raw socket: need timed gaps between chunk writes; mockito has no trickle API.
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind");
        let addr = listener.local_addr().expect("local_addr");
        let gap = Duration::from_millis(40);
        let read_timeout = Duration::from_millis(150);
        let chunks = 6usize;

        tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.expect("accept");
            drain_http_headers(&mut socket).await;
            socket
                .write_all(
                    b"HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nTransfer-Encoding: chunked\r\n\r\n",
                )
                .await
                .expect("write headers");
            for i in 0..chunks {
                let payload = format!("{i:05}");
                let chunk = format!("5\r\n{payload}\r\n");
                socket
                    .write_all(chunk.as_bytes())
                    .await
                    .expect("write chunk");
                tokio::time::sleep(gap).await;
            }
            socket.write_all(b"0\r\n\r\n").await.expect("write end");
        });

        let client = test_chat_client(
            format!("http://{addr}"),
            Duration::from_millis(500),
            read_timeout,
        );
        let response = client
            .http_client
            .get(format!("http://{addr}/"))
            .send()
            .await
            .expect("request should complete");
        let text = response.text().await.expect("body");
        assert_eq!(text.len(), chunks * 5);
    }

    #[tokio::test]
    async fn sse_stream_idle_stall_errors_without_reposting() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;
        use tokio::io::AsyncWriteExt;

        // Raw socket: stalled SSE after the first event; mockito cannot hold the stream open.
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind");
        let addr = listener.local_addr().expect("local_addr");
        let posts = Arc::new(AtomicUsize::new(0));
        let posts_in_server = posts.clone();
        let read_timeout = Duration::from_millis(120);
        const SSE_CHUNK: &[u8] = b"data: {\"id\":\"gen-1\",\"object\":\"chat.completion.chunk\",\"created\":1700000000,\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"partial\"},\"finish_reason\":null}]}\n\n";

        tokio::spawn(async move {
            while let Ok((socket, _)) = listener.accept().await {
                let posts = posts_in_server.clone();
                tokio::spawn(async move {
                    posts.fetch_add(1, Ordering::SeqCst);
                    let mut socket = socket;
                    drain_http_headers(&mut socket).await;
                    socket
                        .write_all(
                            b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n\r\n",
                        )
                        .await
                        .expect("write sse headers");
                    socket.write_all(SSE_CHUNK).await.expect("write sse event");
                    tokio::time::sleep(Duration::from_secs(30)).await;
                });
            }
        });

        let client = test_chat_client(
            format!("http://{addr}"),
            Duration::from_millis(500),
            read_timeout,
        );

        let first_err = tokio::time::timeout(Duration::from_secs(2), async {
            let mut stream = client
                .chat_completion_stream(&sample_params(), NoHooks)
                .await
                .expect("stream opens");
            let mut first_err = None;
            let observe_until = tokio::time::Instant::now() + Duration::from_millis(900);
            while tokio::time::Instant::now() < observe_until {
                let remaining =
                    observe_until.saturating_duration_since(tokio::time::Instant::now());
                match tokio::time::timeout(remaining, stream.next()).await {
                    Ok(Some(Err(err))) if first_err.is_none() => first_err = Some(err),
                    Ok(Some(Err(_))) | Ok(Some(Ok(_))) => {}
                    Ok(None) => break,
                    Err(_) => break,
                }
            }
            first_err.expect("expected a stream error before observe window ended")
        })
        .await
        .expect("stall should surface within bounded time");

        assert!(
            matches!(first_err, APIError::ServerError(_)),
            "{first_err:?}"
        );
        assert_eq!(posts.load(Ordering::SeqCst), 1, "must not re-POST on stall");
    }

    async fn drain_http_headers(socket: &mut tokio::net::TcpStream) {
        use tokio::io::AsyncReadExt;
        let mut buf = Vec::new();
        let mut chunk = [0u8; 256];
        loop {
            let n = socket.read(&mut chunk).await.expect("read request");
            if n == 0 {
                break;
            }
            buf.extend_from_slice(&chunk[..n]);
            if buf.windows(4).any(|w| w == b"\r\n\r\n") {
                break;
            }
        }
    }

    #[test]
    fn default_http_timeouts() {
        assert_eq!(ChatClient::DEFAULT_CONNECT_TIMEOUT, Duration::from_secs(10));
        assert_eq!(ChatClient::DEFAULT_READ_TIMEOUT, Duration::from_secs(300));
    }

    #[test]
    fn debug_redacts_the_api_key() {
        let client = ChatClient::new(
            "super-secret-test-key".into(),
            "https://example.invalid/v1".into(),
        );
        let rendered = format!("{client:?}");
        assert!(!rendered.contains("super-secret-test-key"), "{rendered}");
        assert!(rendered.contains("***"), "{rendered}");
        assert!(
            rendered.contains("https://example.invalid/v1"),
            "{rendered}"
        );
    }
}
