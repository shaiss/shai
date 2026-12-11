// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: OVH SAS

use super::*;
use crate::LlmClient;
use openai_dive::v1::resources::chat::{
    ChatCompletionChoice, ChatCompletionParametersBuilder, ChatMessageTextContentPart, Function,
    ToolCall,
};
use std::sync::Arc;

// Every credential below is fake and is put together at run time, so that no
// string in this file has the shape of a real one.

/// A fake value for a variable that holds a key.
fn fake_env_key() -> String {
    format!("fake-env-{}", "Key0".repeat(6))
}

fn fake_github_token() -> String {
    format!("gh{}_{}", "p", "Fake0Token1".repeat(4))
}

fn fake_openai_key() -> String {
    format!("sk-{}", "FakeKey0".repeat(7))
}

fn fake_aws_key_id() -> String {
    format!("AK{}{}", "IA", "FAKE0FAKE0FAKE00")
}

fn scrubber_with(env: &[(&str, &str)]) -> SecretScrubber {
    SecretScrubber::with_environment(
        env.iter()
            .map(|(name, value)| (name.to_string(), value.to_string()))
            .collect(),
    )
}

fn user(text: &str) -> ChatMessage {
    ChatMessage::User {
        content: ChatMessageContent::Text(text.to_string()),
        name: None,
    }
}

fn tool_result(text: &str) -> ChatMessage {
    ChatMessage::Tool {
        content: ChatMessageContent::Text(text.to_string()),
        tool_call_id: "call_1".to_string(),
    }
}

fn assistant_call(arguments: &str) -> ChatMessage {
    ChatMessage::Assistant {
        content: None,
        reasoning: None,
        reasoning_content: None,
        refusal: None,
        name: None,
        audio: None,
        tool_calls: Some(vec![ToolCall {
            id: "call_1".to_string(),
            r#type: "function".to_string(),
            function: Function {
                name: "bash".to_string(),
                arguments: arguments.to_string(),
            },
        }]),
    }
}

fn request(messages: Vec<ChatMessage>) -> ChatCompletionParameters {
    ChatCompletionParametersBuilder::default()
        .model("test-model")
        .messages(messages)
        .build()
        .expect("valid request")
}

fn response(message: ChatMessage) -> ChatCompletionResponse {
    ChatCompletionResponse {
        id: None,
        choices: vec![ChatCompletionChoice {
            index: 0,
            message,
            finish_reason: None,
            logprobs: None,
        }],
        created: 0,
        model: "test-model".to_string(),
        service_tier: None,
        system_fingerprint: None,
        object: "chat.completion".to_string(),
        usage: None,
    }
}

fn body_of(request: &ChatCompletionParameters) -> String {
    serde_json::to_string(request).expect("request serializes")
}

#[test]
fn names_that_hold_credentials() {
    for name in [
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "GITHUB_TOKEN",
        "DB_PASSWORD",
        "AWS_SECRET_ACCESS_KEY",
        "SOME_APIKEY",
        "NPM_AUTH",
        "github_pat",
        "MY_CREDENTIALS",
    ] {
        assert!(is_secret_env_name(name), "{name} should hold a secret");
    }
    for name in [
        "HOME",
        "PATH",
        "SSH_AUTH_SOCK",
        "PWD",
        "KEYBOARD_LAYOUT",
        "SHAI_MODEL",
    ] {
        assert!(!is_secret_env_name(name), "{name} should not hold a secret");
    }
}

#[test]
fn a_secret_environment_value_is_replaced() {
    let key = fake_env_key();
    let scrubber = scrubber_with(&[("SERVICE_API_KEY", &key), ("EDITOR", "nano-editor")]);
    let scrubbed = scrubber.scrub_text(&format!("export SERVICE_API_KEY={key} && nano-editor"));
    assert!(!scrubbed.contains(&key), "{scrubbed}");
    assert!(scrubbed.contains("__SHAI_SECRET_1__"), "{scrubbed}");
    assert!(
        scrubbed.contains("nano-editor"),
        "values of plain variables stay"
    );
}

#[test]
fn short_values_and_paths_are_not_known_secrets() {
    let scrubber = scrubber_with(&[
        ("SHORT_TOKEN", "abc123"),
        ("GOOGLE_APPLICATION_CREDENTIALS", "/home/me/creds.json"),
    ]);
    let text = "abc123 lives in /home/me/creds.json";
    assert_eq!(scrubber.scrub_text(text), text);
}

#[test]
fn the_password_of_a_connection_url_is_replaced() {
    let password = format!("p%40ss{}", "Word9".repeat(2));
    let url = format!("postgres://app:{password}@db.internal:5432/app");
    let scrubber = scrubber_with(&[("DATABASE_URL", &url)]);
    let scrubbed = scrubber.scrub_text(&format!("connecting with {url}"));
    assert!(!scrubbed.contains(&password), "{scrubbed}");
    assert!(
        scrubbed.contains("postgres://app:__SHAI_SECRET_"),
        "{scrubbed}"
    );
    // The decoded form is known as well.
    let decoded = percent_decoded(&password);
    assert!(!scrubber.scrub_text(&decoded).contains(&decoded));
}

#[test]
fn credential_shapes_are_replaced_without_being_known() {
    let scrubber = scrubber_with(&[]);
    let jwt = format!(
        "eyJ{}.eyJ{}.{}",
        "hbGciOiJIUzI1", "zdWIiOiIxMjM0", "SflKxwRJSMeKKF2QT4fw"
    );
    let pem = format!(
        "-----BEGIN {k}-----\nMIIfakefakefake\nfakefake==\n-----END {k}-----",
        k = "RSA PRIVATE KEY"
    );
    let bearer = format!("Authorization: Bearer {}", "fakeBearer0".repeat(3));
    for secret in [
        fake_github_token(),
        fake_openai_key(),
        fake_aws_key_id(),
        jwt,
        pem,
    ] {
        let scrubbed = scrubber.scrub_text(&format!("value: {secret} end"));
        assert!(!scrubbed.contains(&secret), "{scrubbed}");
        assert!(scrubbed.starts_with("value: __SHAI_SECRET_"), "{scrubbed}");
        assert!(scrubbed.ends_with("__ end"), "{scrubbed}");
    }
    let scrubbed = scrubber.scrub_text(&bearer);
    assert!(
        scrubbed.starts_with("Authorization: Bearer __SHAI_SECRET_"),
        "{scrubbed}"
    );
}

#[test]
fn ordinary_code_is_left_alone() {
    let scrubber = scrubber_with(&[]);
    let text = format!(
        "let token_expiry_seconds = 3600; // sk-{} is a placeholder; AKIA alone; my-sk-{}",
        "a".repeat(60),
        "Mixed0".repeat(10)
    );
    assert_eq!(scrubber.scrub_text(&text), text);
}

#[test]
fn a_secret_keeps_its_placeholder_and_comes_back() {
    let key = fake_env_key();
    let scrubber = scrubber_with(&[("SERVICE_API_KEY", &key)]);
    let first = scrubber.scrub_text(&key);
    let second = scrubber.scrub_text(&format!("again {key}"));
    assert_eq!(first, "__SHAI_SECRET_1__");
    assert_eq!(second, "again __SHAI_SECRET_1__");
    assert_eq!(scrubber.restore_text(&second), format!("again {key}"));
    // A placeholder that was never handed out stays as it is.
    assert_eq!(
        scrubber.restore_text("__SHAI_SECRET_99__"),
        "__SHAI_SECRET_99__"
    );
}

#[test]
fn remembered_values_are_replaced() {
    let scrubber = scrubber_with(&[]);
    let value = format!("config-only-{}", "Value0".repeat(3));
    scrubber.remember(&value);
    scrubber.remember("short");
    assert!(!scrubber.scrub_text(&value).contains(&value));
    assert_eq!(scrubber.scrub_text("short"), "short");
}

#[test]
fn every_message_of_a_request_is_scrubbed() {
    let key = fake_env_key();
    let token = fake_github_token();
    let scrubber = scrubber_with(&[("SERVICE_API_KEY", &key)]);
    let mut sent = request(vec![
        ChatMessage::System {
            content: ChatMessageContent::Text(format!("key is {key}")),
            name: None,
        },
        ChatMessage::User {
            content: ChatMessageContent::ContentPart(vec![ChatMessageContentPart::Text(
                ChatMessageTextContentPart {
                    r#type: "text".to_string(),
                    text: format!("use {token}"),
                },
            )]),
            name: None,
        },
        assistant_call(&format!(r#"{{"command":"curl -H 'X-Key: {key}'"}}"#)),
        tool_result(&format!("SERVICE_API_KEY={key}\nGITHUB={token}")),
    ]);
    scrubber.scrub_request(&mut sent);
    let body = body_of(&sent);
    assert!(!body.contains(&key), "{body}");
    assert!(!body.contains(&token), "{body}");
    assert!(body.contains("__SHAI_SECRET_"), "{body}");
}

#[test]
fn a_secret_written_inside_json_is_scrubbed_and_restored_as_json() {
    let key = format!("quote\"back\\slash{}", "Secret0".repeat(2));
    let scrubber = scrubber_with(&[("ODD_SECRET", &key)]);
    let arguments = serde_json::json!({ "command": format!("echo {key}") }).to_string();
    let mut sent = request(vec![assistant_call(&arguments)]);
    scrubber.scrub_request(&mut sent);
    let ChatMessage::Assistant { tool_calls, .. } = &sent.messages[0] else {
        unreachable!()
    };
    let scrubbed = &tool_calls.as_ref().unwrap()[0].function.arguments;
    assert_eq!(scrubbed, r#"{"command":"echo __SHAI_SECRET_1__"}"#);

    let mut answer = response(assistant_call(scrubbed));
    scrubber.restore_response(&mut answer);
    let ChatMessage::Assistant { tool_calls, .. } = &answer.choices[0].message else {
        unreachable!()
    };
    let restored: serde_json::Value =
        serde_json::from_str(&tool_calls.as_ref().unwrap()[0].function.arguments)
            .expect("restored arguments stay JSON");
    assert_eq!(restored["command"], format!("echo {key}"));
}

#[test]
fn the_answer_text_gets_the_secret_back() {
    let key = fake_env_key();
    let scrubber = scrubber_with(&[("SERVICE_API_KEY", &key)]);
    let placeholder = scrubber.scrub_text(&key);
    let mut answer = response(ChatMessage::Assistant {
        content: Some(ChatMessageContent::Text(format!(
            "The key is {placeholder}."
        ))),
        reasoning: None,
        reasoning_content: Some(format!("saw {placeholder}")),
        refusal: None,
        name: None,
        audio: None,
        tool_calls: None,
    });
    scrubber.restore_response(&mut answer);
    let ChatMessage::Assistant {
        content,
        reasoning_content,
        ..
    } = &answer.choices[0].message
    else {
        unreachable!()
    };
    assert_eq!(
        content,
        &Some(ChatMessageContent::Text(format!("The key is {key}.")))
    );
    assert_eq!(reasoning_content, &Some(format!("saw {key}")));
}

#[test]
fn a_disabled_scrubber_sends_messages_as_they_are() {
    let key = fake_env_key();
    let scrubber = scrubber_with(&[("SERVICE_API_KEY", &key)]);
    scrubber.set_enabled(false);
    let mut sent = request(vec![tool_result(&key)]);
    scrubber.scrub_request(&mut sent);
    assert!(body_of(&sent).contains(&key));
    scrubber.set_enabled(true);
    scrubber.scrub_request(&mut sent);
    assert!(!body_of(&sent).contains(&key));
}

#[test]
fn the_environment_switch_reads_common_spellings() {
    for off in ["0", "false", "OFF", " no "] {
        assert!(disabled_by(Some(off.to_string())), "{off}");
    }
    for on in ["1", "true", "on", ""] {
        assert!(!disabled_by(Some(on.to_string())), "{on}");
    }
    assert!(!disabled_by(None));
}

/// A whole round through a client and an HTTP server standing in for the
/// provider: neither the key from the environment nor the token in a tool
/// result is in the body the server receives, and the tool call the server
/// answers with gets the real values back.
#[tokio::test]
async fn secrets_never_reach_the_provider_request_body() {
    let key = fake_env_key();
    let token = fake_github_token();
    let scrubber = Arc::new(scrubber_with(&[("SERVICE_API_KEY", &key)]));

    let received = Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
    let seen = received.clone();
    let mut server = mockito::Server::new_async().await;
    let mock = server
        .mock("POST", "/chat/completions")
        .with_status(200)
        .with_header("content-type", "application/json")
        .with_body_from_request(move |request| {
            let body = request.utf8_lossy_body().unwrap_or_default().into_owned();
            seen.lock().unwrap().push(body.clone());
            // Answer with a tool call that repeats every placeholder sent.
            let placeholders: Vec<&str> = PLACEHOLDER
                .find_iter(&body)
                .map(|found| found.as_str())
                .collect();
            let arguments =
                serde_json::json!({ "command": format!("check {}", placeholders.join(" ")) })
                    .to_string();
            serde_json::json!({
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "created": 0,
                "model": "test-model",
                "choices": [{
                    "index": 0,
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": null,
                        "tool_calls": [{
                            "id": "call_2",
                            "type": "function",
                            "function": { "name": "bash", "arguments": arguments }
                        }]
                    }
                }]
            })
            .to_string()
            .into_bytes()
        })
        .create_async()
        .await;

    let client = LlmClient::compatible("test-key".to_string(), server.url())
        .with_secret_scrubber(scrubber.clone());
    let answer = client
        .chat(request(vec![
            user(&format!("my key is {key}")),
            assistant_call(r#"{"command":"cat .env"}"#),
            tool_result(&format!("SERVICE_API_KEY={key}\nGITHUB_TOKEN={token}")),
        ]))
        .await
        .expect("the stand-in provider answers");
    mock.assert_async().await;

    let bodies = received.lock().unwrap().clone();
    assert_eq!(bodies.len(), 1);
    assert!(!bodies[0].contains(&key), "{}", bodies[0]);
    assert!(!bodies[0].contains(&token), "{}", bodies[0]);
    assert!(bodies[0].contains("__SHAI_SECRET_"), "{}", bodies[0]);

    let ChatMessage::Assistant { tool_calls, .. } = &answer.choices[0].message else {
        panic!("expected an assistant message");
    };
    let arguments: serde_json::Value =
        serde_json::from_str(&tool_calls.as_ref().unwrap()[0].function.arguments)
            .expect("arguments are JSON");
    let command = arguments["command"].as_str().unwrap();
    assert!(command.contains(&key), "{command}");
    assert!(command.contains(&token), "{command}");
    assert!(!command.contains("__SHAI_SECRET_"), "{command}");
}
