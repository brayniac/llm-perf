use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::path::Path;
use tokio::sync::mpsc;

use crate::client::{
    CompletionRequest, CompletionResponse, ForcedRequest, OpenAIClient, TokenLogprob,
};
use crate::config::LogprobsMode;

/// A record of logprobs for a single prompt/response pair
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LogprobRecord {
    /// Index of the prompt in the input file
    pub prompt_index: usize,
    /// The original prompt text
    pub prompt: String,
    /// Token-level logprobs from the response
    pub tokens: Vec<TokenLogprob>,
    /// Forced mode: the number of context tokens C sent as the prompt.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_tokens: Option<u32>,
    /// Forced mode: the number of scored (forced) tokens K.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scored_tokens: Option<u32>,
    /// Forced mode: the K token ids the grammar forced, in order. `tokens[j].id`
    /// equals `scored_ids[j]`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scored_ids: Option<Vec<u32>>,
    // `mode` stays the last field: slipway checks that a record line ends with
    // it (`toml.rs` `RAW_RECORD_END`).
    /// How the prompt was sent. Records written before the field existed
    /// were all chat captures, so a missing field reads as `chat`.
    #[serde(default)]
    pub mode: LogprobsMode,
}

/// The `/completions` request for one prompt in raw mode: the prompt text
/// with no chat template, and `logprobs` set to the number of top tokens.
/// `max_tokens` defaults to 1, so the capture is the token that follows the
/// prompt. Sampling is greedy: the top-N values do not depend on it, and a
/// prompt whose next token llama-server returns no logprobs for (see
/// `parse_completion_logprobs`) is then the same prompt on repeated runs of
/// the same model file, server build and hardware. Captures of different
/// quantizations can skip different prompts.
pub fn raw_request(
    model: &str,
    prompt: &str,
    max_tokens: Option<u32>,
    top_logprobs: u8,
) -> CompletionRequest {
    CompletionRequest {
        model: model.to_string(),
        prompt: prompt.to_string(),
        max_tokens: Some(max_tokens.unwrap_or(1)),
        temperature: Some(0.0),
        top_p: None,
        frequency_penalty: None,
        presence_penalty: None,
        stop: None,
        // `OpenAIClient::completion` reads one JSON body.
        stream: Some(false),
        logprobs: Some(top_logprobs),
    }
}

/// The result of sending one prompt.
#[derive(Debug)]
pub enum Capture {
    /// The server returned logprobs for at least one token.
    Record(LogprobRecord),
    /// The server answered without logprobs.
    Empty,
    /// The request failed after the client's retries.
    Failed(anyhow::Error),
}

/// Send prompt `prompt_index` in `mode` and collect its token logprobs.
/// `max_tokens` is the resolved `[endpoint]`/prompt limit. `Err` is an error
/// the `logprobs` subcommand stops on: in chat mode, any error reading the
/// stream after the response started; in raw mode, a `/completions` logprobs
/// shape this module does not read, which would repeat for every prompt.
pub async fn capture_prompt(
    client: &OpenAIClient,
    mode: LogprobsMode,
    prompt_index: usize,
    prompt: &str,
    max_tokens: Option<u32>,
    top_logprobs: u8,
) -> Result<Capture> {
    let tokens = match mode {
        LogprobsMode::Forced => {
            anyhow::bail!("forced mode sends passages with capture_forced, not capture_prompt")
        }
        LogprobsMode::Chat => {
            let request = client.create_request(prompt, max_tokens, Some(true), Some(top_logprobs));
            match client.chat_completion_stream(request).await {
                Ok(mut stream) => {
                    while stream.next_chunk().await?.is_some() {}
                    stream.logprobs().to_vec()
                }
                Err(e) => return Ok(Capture::Failed(e)),
            }
        }
        LogprobsMode::Raw => {
            let request = raw_request(client.model(), prompt, max_tokens, top_logprobs);
            match client.completion(request).await {
                Ok(resp) => parse_completion_logprobs(&resp)
                    .map_err(|e| e.context(format!("prompt {prompt_index}")))?,
                Err(e) => return Ok(Capture::Failed(e)),
            }
        }
    };
    if tokens.is_empty() {
        return Ok(Capture::Empty);
    }
    Ok(Capture::Record(LogprobRecord {
        prompt_index,
        prompt: prompt.to_string(),
        tokens,
        context_tokens: None,
        scored_tokens: None,
        scored_ids: None,
        mode,
    }))
}

/// One line of a forced-mode corpus: a passage whose first `context_tokens`
/// (C) tokens are sent as the prompt and whose next `scored_tokens` (K)
/// tokens are forced and scored.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ForcedPassage {
    pub text: String,
    pub context_tokens: u32,
    pub scored_tokens: u32,
}

/// Parse a forced-mode corpus (`[input] file`, one [`ForcedPassage`] per
/// line) and check it before any request is sent. Blank lines are skipped.
/// Refused: a line that does not parse (skipping it would change the corpus
/// between baseline and quant), lines that disagree on C or K, C = 0, K = 0,
/// an empty corpus, and an `[endpoint] max_tokens` (`max_tokens`) other than K.
pub fn load_forced_corpus(contents: &str, max_tokens: Option<u32>) -> Result<Vec<ForcedPassage>> {
    let mut passages: Vec<ForcedPassage> = Vec::new();
    for (line_num, line) in contents.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let passage: ForcedPassage = serde_json::from_str(line)
            .map_err(|e| anyhow::anyhow!("corpus line {}: {e}", line_num + 1))?;
        if let Some(first) = passages.first()
            && (passage.context_tokens != first.context_tokens
                || passage.scored_tokens != first.scored_tokens)
        {
            anyhow::bail!(
                "corpus line {} has context_tokens = {}, scored_tokens = {}, but the first \
                 passage has context_tokens = {}, scored_tokens = {}; every passage must \
                 use the same C and K",
                line_num + 1,
                passage.context_tokens,
                passage.scored_tokens,
                first.context_tokens,
                first.scored_tokens
            );
        }
        passages.push(passage);
    }
    let Some(first) = passages.first() else {
        anyhow::bail!("the forced-mode corpus has no passages");
    };
    if first.context_tokens == 0 {
        // With no context the request's prompt is empty. llama-server's
        // `/completions` returns `logprobs: null` for an empty prompt (fixture
        // `completions-logprobs.jsonl`, case `empty_prompt`); `/completion`
        // with an empty prompt was not captured.
        anyhow::bail!("context_tokens must be at least 1");
    }
    if first.scored_tokens == 0 {
        anyhow::bail!("scored_tokens must be at least 1");
    }
    if let Some(max_tokens) = max_tokens
        && max_tokens != first.scored_tokens
    {
        anyhow::bail!(
            "[endpoint] max_tokens = {max_tokens} but the corpus scores {} tokens per passage; \
             forced mode generates exactly scored_tokens, so leave max_tokens unset or set it \
             to {}",
            first.scored_tokens,
            first.scored_tokens
        );
    }
    Ok(passages)
}

/// The grammar that allows exactly `scored`, in order: `root ::= <[s0]> <[s1]> ...`.
/// llama-server's GBNF reads `<[id]>` as the token with that id.
pub fn forced_grammar(scored: &[u32]) -> String {
    let mut g = String::from("root ::=");
    for id in scored {
        g.push_str(&format!(" <[{id}]>"));
    }
    g
}

/// The `/completion` request that sends `context` and forces `scored`, with
/// `top_n` alternatives per position. Greedy, and the prompt cache is off.
pub fn forced_request(context: &[u32], scored: &[u32], top_n: u8) -> ForcedRequest {
    ForcedRequest {
        prompt: context.to_vec(),
        n_predict: scored.len() as u32,
        temperature: 0.0,
        n_probs: top_n,
        grammar: forced_grammar(scored),
        cache_prompt: false,
    }
}

/// The K entries of a forced `/completion` response, checked against the
/// forced ids `scored`.
///
/// Reads `completion_probabilities`: one entry per generated token with `id`,
/// `token`, `logprob` and `top_logprobs` (each with `id`, `token`, `logprob`),
/// as llama-server b12977 returns it (fixture
/// `qwen3.5-0.8b-q2_k/completion-forced.jsonl`). Fails unless there are
/// exactly `scored.len()` entries and entry j's `id` is `scored[j]`. A forced
/// token that ends mid-character gets no entry, so a passage with a
/// multi-byte character split across tokens in its scored span fails here on
/// the count.
pub fn parse_forced_response(
    resp: &serde_json::Value,
    scored: &[u32],
) -> Result<Vec<TokenLogprob>> {
    let Some(probs) = resp.get("completion_probabilities") else {
        let keys: Vec<&str> = resp
            .as_object()
            .map(|o| o.keys().map(String::as_str).collect())
            .unwrap_or_default();
        anyhow::bail!("/completion returned no `completion_probabilities` (keys: {keys:?})");
    };
    let entries: Vec<TokenLogprob> = serde_json::from_value(probs.clone())
        .map_err(|e| anyhow::anyhow!("/completion completion_probabilities: {e}"))?;
    if entries.len() != scored.len() {
        anyhow::bail!(
            "/completion returned {} entries for {} forced tokens; a forced token that ends \
             inside a multi-byte character gets no entry",
            entries.len(),
            scored.len()
        );
    }
    for (j, (entry, &want)) in entries.iter().zip(scored).enumerate() {
        if entry.id != Some(want) {
            let got = entry
                .id
                .map_or_else(|| "no id".to_string(), |id| format!("id {id}"));
            anyhow::bail!("/completion entry at position {j} has {got}, expected forced id {want}");
        }
    }
    Ok(entries)
}

/// Capture passage `prompt_index` in forced mode: tokenize its text, send the
/// first C tokens with a grammar forcing the next K, and check that the
/// response has one entry per forced token with the forced id. Every failure
/// is an `Err`, including a request that fails after the client's retries:
/// dropping a passage for one model would change the corpus between the
/// baseline and the quant.
pub async fn capture_forced(
    client: &OpenAIClient,
    prompt_index: usize,
    passage: &ForcedPassage,
    top_n: u8,
) -> Result<LogprobRecord> {
    let c = passage.context_tokens as usize;
    let k = passage.scored_tokens as usize;
    let ctx = || format!("passage {prompt_index}");
    let ids = client.tokenize_ids(&passage.text).await.with_context(ctx)?;
    if ids.len() < c + k {
        anyhow::bail!(
            "passage {prompt_index} has {} tokens, fewer than context_tokens + scored_tokens = {}",
            ids.len(),
            c + k
        );
    }
    let scored = &ids[c..c + k];
    let request = forced_request(&ids[..c], scored, top_n);
    let resp = client.completion_native(&request).await.with_context(ctx)?;
    let tokens = parse_forced_response(&resp, scored).with_context(ctx)?;
    Ok(LogprobRecord {
        prompt_index,
        prompt: passage.text.clone(),
        tokens,
        context_tokens: Some(passage.context_tokens),
        scored_tokens: Some(passage.scored_tokens),
        scored_ids: Some(scored.to_vec()),
        mode: LogprobsMode::Forced,
    })
}

/// Token logprobs from a non-streamed `/completions` response.
///
/// Reads llama-server's shape, `choices[0].logprobs.content`: one entry per
/// generated token with a `top_logprobs` array, the same entries
/// `/chat/completions` returns. Returns an empty list when the server sent no
/// logprobs (`null`). llama-server sends `null` for an empty prompt, and when
/// the generated token ends in an incomplete UTF-8 character, as a byte-level
/// token inside an emoji can: it stores no logprobs for such a token. Any other
/// shape is an error, including the legacy OpenAI shape (`tokens`,
/// `token_logprobs`, and `top_logprobs` as a list of maps).
pub fn parse_completion_logprobs(resp: &CompletionResponse) -> Result<Vec<TokenLogprob>> {
    let Some(choice) = resp.choices.first() else {
        return Ok(Vec::new());
    };
    let logprobs = match &choice.logprobs {
        None | Some(serde_json::Value::Null) => return Ok(Vec::new()),
        Some(v) => v,
    };
    let Some(content) = logprobs.get("content") else {
        let keys: Vec<&str> = logprobs
            .as_object()
            .map(|o| o.keys().map(String::as_str).collect())
            .unwrap_or_default();
        anyhow::bail!(
            "/completions returned logprobs without a `content` array (keys: {keys:?}); \
             raw mode reads llama-server's shape and not the legacy OpenAI shape"
        );
    };
    let tokens: Option<Vec<TokenLogprob>> = serde_json::from_value(content.clone())
        .map_err(|e| anyhow::anyhow!("/completions logprobs.content: {e}"))?;
    Ok(tokens.unwrap_or_default())
}

/// Asynchronous writer that receives LogprobRecords via a channel and writes them as JSONL
pub struct LogprobWriter {
    rx: mpsc::Receiver<LogprobRecord>,
    output_path: std::path::PathBuf,
}

impl LogprobWriter {
    /// Create a new LogprobWriter and its sender channel
    pub fn new(
        output_path: std::path::PathBuf,
        buffer_size: usize,
    ) -> (mpsc::Sender<LogprobRecord>, Self) {
        let (tx, rx) = mpsc::channel(buffer_size);
        (tx, Self { rx, output_path })
    }

    /// Run the writer loop, consuming records from the channel and writing to disk
    pub async fn run(mut self) -> Result<()> {
        use tokio::io::AsyncWriteExt;

        let file = tokio::fs::File::create(&self.output_path).await?;
        let mut writer = tokio::io::BufWriter::new(file);

        while let Some(record) = self.rx.recv().await {
            let json = serde_json::to_string(&record)?;
            writer.write_all(json.as_bytes()).await?;
            writer.write_all(b"\n").await?;
        }

        writer.flush().await?;
        log::info!("Logprobs written to {}", self.output_path.display());
        Ok(())
    }
}

/// Load logprob records from a JSONL file.
///
/// A line that does not parse is skipped with a warning in a chat or raw
/// capture. In a forced capture it is an error: a dropped passage would make
/// the baseline and the candidate cover different corpora. A file is treated
/// as forced when any record in it parses with `mode` `forced`, or when the
/// line that fails is a JSON object whose `mode` is `"forced"`.
pub fn load_logprob_file(path: &Path) -> Result<Vec<LogprobRecord>> {
    let contents = std::fs::read_to_string(path)?;
    let mut records = Vec::new();
    let mut unparsed: Vec<(usize, String, bool)> = Vec::new();

    for (line_num, line) in contents.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        match serde_json::from_str::<LogprobRecord>(line) {
            Ok(record) => records.push(record),
            Err(e) => unparsed.push((line_num + 1, e.to_string(), line_declares_forced(line))),
        }
    }

    let forced = records.iter().any(|r| r.mode == LogprobsMode::Forced)
        || unparsed.iter().any(|(_, _, f)| *f);
    if forced && let Some((line, e, _)) = unparsed.first() {
        anyhow::bail!(
            "{} line {line}: {e}; a forced capture must parse in full, since a skipped \
             passage would change the corpus",
            path.display()
        );
    }
    for (line, e, _) in &unparsed {
        log::warn!("Failed to parse logprob record at line {line}: {e}");
    }

    Ok(records)
}

/// True when `line` is a JSON object with `"mode": "forced"`.
fn line_declares_forced(line: &str) -> bool {
    serde_json::from_str::<serde_json::Value>(line)
        .ok()
        .and_then(|v| v.get("mode")?.as_str().map(|m| m == "forced"))
        .unwrap_or(false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::client::{ClientConfig, DEFAULT_POOL_IDLE_TIMEOUT, OpenAIClient};

    const FIXTURE: &str =
        include_str!("../tests/fixtures/llama-server/qwen3.5-0.8b-q2_k/completions-logprobs.jsonl");

    /// The line of the fixture captured for `case`.
    fn captured(case: &str) -> serde_json::Value {
        FIXTURE
            .lines()
            .map(|l| serde_json::from_str::<serde_json::Value>(l).unwrap())
            .find(|v| v["case"] == case)
            .unwrap_or_else(|| panic!("no fixture case {case}"))
    }

    fn captured_response(case: &str) -> CompletionResponse {
        serde_json::from_value(captured(case)["response"].clone()).unwrap()
    }

    #[test]
    fn parses_captured_top_n() {
        let tokens = parse_completion_logprobs(&captured_response("legacy_logprobs_int")).unwrap();
        assert_eq!(tokens.len(), 1);
        let top: Vec<(&str, f64)> = tokens[0]
            .top_logprobs
            .iter()
            .map(|t| (t.token.as_str(), t.logprob))
            .collect();
        assert_eq!(
            top,
            [
                (" located", -2.1098644733428955),
                (" a", -2.431964159011841),
                (" the", -3.2865307331085205),
                (" rich", -3.3819515705108643),
                (" ", -3.5938351154327393),
            ]
        );
        // The sampled token is not always the most likely one.
        assert_eq!(tokens[0].token, " in");
    }

    #[test]
    fn parses_captured_top_20_and_multibyte_tokens() {
        let tokens = parse_completion_logprobs(&captured_response("top20")).unwrap();
        assert_eq!(tokens[0].top_logprobs.len(), 20);
        let tokens = parse_completion_logprobs(&captured_response("cjk")).unwrap();
        assert_eq!(tokens[0].top_logprobs[3].token, "東京");
    }

    #[test]
    fn captured_null_logprobs_is_empty() {
        for case in ["empty_prompt", "no_logprobs"] {
            let tokens = parse_completion_logprobs(&captured_response(case)).unwrap();
            assert!(tokens.is_empty(), "{case}");
        }
    }

    #[test]
    fn logprobs_true_returns_one_alternative() {
        // Why raw mode sends an integer: llama-server reads `logprobs` as
        // `n_probs`, so `true` is 1, and `top_logprobs` is ignored here.
        for case in ["logprobs_bool_true", "logprobs_bool_true_top_logprobs"] {
            let tokens = parse_completion_logprobs(&captured_response(case)).unwrap();
            assert_eq!(tokens[0].top_logprobs.len(), 1, "{case}");
        }
    }

    #[test]
    fn legacy_openai_shape_is_refused() {
        let resp: CompletionResponse = serde_json::from_value(serde_json::json!({
            "choices": [{"text": " Paris", "index": 0, "finish_reason": "length",
                "logprobs": {"tokens": [" Paris"], "token_logprobs": [-0.1],
                    "top_logprobs": [{" Paris": -0.1, " a": -2.5}], "text_offset": [24]}}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6}
        }))
        .unwrap();
        let err = parse_completion_logprobs(&resp).unwrap_err().to_string();
        assert!(err.contains("without a `content` array"), "{err}");
        assert!(err.contains("token_logprobs"), "{err}");
    }

    #[test]
    fn raw_request_body() {
        let body = serde_json::to_value(raw_request("m", "The capital of France is", Some(1), 20))
            .unwrap();
        assert_eq!(
            body,
            serde_json::json!({
                "model": "m",
                "prompt": "The capital of France is",
                "max_tokens": 1,
                "temperature": 0.0,
                "stream": false,
                "logprobs": 20,
            })
        );
    }

    #[test]
    fn raw_request_max_tokens_defaults_to_one() {
        // Without a limit llama-server generates until EOS or the context ends.
        assert_eq!(raw_request("m", "p", None, 5).max_tokens, Some(1));
        assert_eq!(raw_request("m", "p", Some(4), 5).max_tokens, Some(4));
    }

    #[test]
    fn greedy_and_sampled_top_n_agree() {
        // Why raw mode can sample greedily: llama-server's top-N are the
        // pre-sampling probabilities.
        let top = |case| {
            parse_completion_logprobs(&captured_response(case)).unwrap()[0]
                .top_logprobs
                .iter()
                .map(|t| (t.token.clone(), t.logprob))
                .collect::<Vec<_>>()
        };
        assert_eq!(top("greedy"), top("legacy_logprobs_int"));
    }

    #[test]
    fn captured_partial_utf8_token_has_no_logprobs() {
        let tokens = parse_completion_logprobs(&captured_response("sampled_partial_utf8")).unwrap();
        assert!(tokens.is_empty());
        // A fragment among the alternatives is returned with an empty token.
        let tokens = parse_completion_logprobs(&captured_response("top_partial_utf8")).unwrap();
        assert_eq!(tokens[0].top_logprobs[1].token, "");
    }

    #[test]
    fn record_without_mode_reads_as_chat() {
        let line = r#"{"prompt_index":0,"prompt":"p","tokens":[{"token":"X","logprob":-2.9,"top_logprobs":[{"token":"Y","logprob":-2.2}]}]}"#;
        let r: LogprobRecord = serde_json::from_str(line).unwrap();
        assert_eq!(r.mode, LogprobsMode::Chat);
        let r = LogprobRecord {
            mode: LogprobsMode::Raw,
            ..r
        };
        let v = serde_json::to_value(&r).unwrap();
        assert_eq!(v["mode"], "raw");
    }

    fn mock_client(server: &mockito::ServerGuard) -> OpenAIClient {
        OpenAIClient::new(ClientConfig {
            base_url: format!("{}/v1", server.url()),
            api_key: None,
            model: "local".to_string(),
            timeout: std::time::Duration::from_secs(5),
            max_retries: 0,
            connection_retries: 0,
            retry_initial_delay_ms: 1,
            retry_max_delay_ms: 1,
            pool_size: 1,
            stream_idle_timeout: None,
            retry_on_timeout: false,
            chat_template_kwargs: None,
            ignore_eos: None,
            pool_idle_timeout: DEFAULT_POOL_IDLE_TIMEOUT,
        })
        .unwrap()
    }

    /// Mocks for both endpoints; the one `mode` must not use expects no call.
    async fn mock_endpoints(
        server: &mut mockito::ServerGuard,
        mode: LogprobsMode,
        status: usize,
        body: &str,
    ) -> (mockito::Mock, mockito::Mock) {
        let (raw_hits, chat_hits) = match mode {
            LogprobsMode::Raw => (1, 0),
            LogprobsMode::Chat => (0, 1),
            LogprobsMode::Forced => (0, 0),
        };
        let raw = server
            .mock("POST", "/v1/completions")
            .match_body(mockito::Matcher::Json(serde_json::json!({
                "model": "local",
                "prompt": "The capital of France is",
                "max_tokens": 1,
                "temperature": 0.0,
                "stream": false,
                "logprobs": 5,
            })))
            .with_status(status)
            .with_body(body)
            .expect(raw_hits)
            .create_async()
            .await;
        let chat = server
            .mock("POST", "/v1/chat/completions")
            .match_body(mockito::Matcher::PartialJson(serde_json::json!({
                "messages": [{"role": "user", "content": "The capital of France is"}],
                "logprobs": true,
                "top_logprobs": 5,
            })))
            .with_status(status)
            .with_body(body)
            .expect(chat_hits)
            .create_async()
            .await;
        (raw, chat)
    }

    async fn capture(mode: LogprobsMode, status: usize, body: &str) -> Result<Capture> {
        let mut server = mockito::Server::new_async().await;
        let (raw, chat) = mock_endpoints(&mut server, mode, status, body).await;
        let client = mock_client(&server);
        let out = capture_prompt(&client, mode, 7, "The capital of France is", None, 5).await;
        raw.assert_async().await;
        chat.assert_async().await;
        out
    }

    #[tokio::test]
    async fn raw_capture_posts_to_completions_and_records_raw() {
        let body = captured("legacy_logprobs_int")["response"].to_string();
        let Capture::Record(r) = capture(LogprobsMode::Raw, 200, &body).await.unwrap() else {
            panic!("expected a record");
        };
        assert_eq!(r.mode, LogprobsMode::Raw);
        assert_eq!(r.prompt_index, 7);
        assert_eq!(r.tokens[0].top_logprobs.len(), 5);
    }

    #[tokio::test]
    async fn chat_capture_posts_to_chat_completions_and_records_chat() {
        // One streamed chunk carrying the captured chat logprobs.
        let lp = captured("chat_same_prompt")["response"]["choices"][0]["logprobs"].clone();
        let chunk = serde_json::json!({
            "id": "x", "object": "chat.completion.chunk", "created": 1, "model": "local",
            "choices": [{"index": 0, "delta": {"content": "using"}, "finish_reason": null,
                "logprobs": lp}],
        });
        let body = format!("data: {chunk}\n\ndata: [DONE]\n\n");
        let Capture::Record(r) = capture(LogprobsMode::Chat, 200, &body).await.unwrap() else {
            panic!("expected a record");
        };
        assert_eq!(r.mode, LogprobsMode::Chat);
        assert_eq!(r.tokens[0].top_logprobs[0].token, "<think>");
    }

    #[tokio::test]
    async fn raw_capture_without_logprobs_is_empty() {
        let body = captured("sampled_partial_utf8")["response"].to_string();
        let out = capture(LogprobsMode::Raw, 200, &body).await.unwrap();
        assert!(matches!(out, Capture::Empty), "{out:?}");
    }

    #[tokio::test]
    async fn raw_capture_request_error_is_failed_not_fatal() {
        let out = capture(LogprobsMode::Raw, 400, r#"{"error":"bad"}"#)
            .await
            .unwrap();
        assert!(matches!(out, Capture::Failed(_)), "{out:?}");
    }

    #[tokio::test]
    async fn raw_capture_unknown_shape_is_fatal() {
        let body = serde_json::json!({
            "choices": [{"text": " Paris", "index": 0, "finish_reason": "length",
                "logprobs": {"tokens": [" Paris"], "token_logprobs": [-0.1],
                    "top_logprobs": [{" Paris": -0.1}], "text_offset": [24]}}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6}
        });
        let err = capture(LogprobsMode::Raw, 200, &body.to_string())
            .await
            .unwrap_err();
        assert!(format!("{err:#}").contains("prompt 7"), "{err:#}");
    }

    // Forced mode.

    const FORCED_FIXTURE: &str =
        include_str!("../tests/fixtures/llama-server/qwen3.5-0.8b-q2_k/completion-forced.jsonl");

    /// The line of the forced fixture captured for `case`.
    fn forced_case(case: &str) -> serde_json::Value {
        FORCED_FIXTURE
            .lines()
            .map(|l| serde_json::from_str::<serde_json::Value>(l).unwrap())
            .find(|v| v["case"] == case)
            .unwrap_or_else(|| panic!("no fixture case {case}"))
    }

    /// The forced ids of the fixture's `case`, read from its `/tokenize`
    /// response and the C and K of its forced request.
    fn fixture_scored(tokenize_case: &str, forced_case_name: &str) -> Vec<u32> {
        let ids: Vec<u32> =
            serde_json::from_value(forced_case(tokenize_case)["response"]["tokens"].clone())
                .unwrap();
        let req = &forced_case(forced_case_name)["request"];
        let c = req["prompt"].as_array().unwrap().len();
        let k = req["n_predict"].as_u64().unwrap() as usize;
        ids[c..c + k].to_vec()
    }

    #[test]
    fn forced_request_body_is_exactly_the_experiments_body() {
        let body =
            serde_json::to_value(forced_request(&[11, 12, 13, 14], &[21, 22, 23], 20)).unwrap();
        assert_eq!(
            body,
            serde_json::json!({
                "prompt": [11, 12, 13, 14],
                "n_predict": 3,
                "temperature": 0.0,
                "n_probs": 20,
                "grammar": "root ::= <[21]> <[22]> <[23]>",
                "cache_prompt": false,
            })
        );
    }

    #[test]
    fn forced_request_matches_the_fixture_request() {
        // The fixture's request is the one slipway's capture.py sent. It
        // writes `temperature` as the integer 0.
        for (tok, forced) in [
            ("ascii_tokenize", "ascii_forced"),
            ("non_ascii_tokenize", "non_ascii_forced"),
        ] {
            let mut want = forced_case(forced)["request"].clone();
            want["temperature"] = serde_json::json!(0.0);
            let prompt: Vec<u32> = serde_json::from_value(want["prompt"].clone()).unwrap();
            let got =
                serde_json::to_value(forced_request(&prompt, &fixture_scored(tok, forced), 20))
                    .unwrap();
            assert_eq!(got, want, "{forced}");
        }
    }

    #[test]
    fn fixture_forced_response_parses_to_k_entries_with_ids() {
        let scored = fixture_scored("ascii_tokenize", "ascii_forced");
        assert_eq!(scored.len(), 8);
        let entries =
            parse_forced_response(&forced_case("ascii_forced")["response"], &scored).unwrap();
        assert_eq!(entries.len(), 8);
        let ids: Vec<Option<u32>> = entries.iter().map(|e| e.id).collect();
        let want: Vec<Option<u32>> = scored.iter().copied().map(Some).collect();
        assert_eq!(ids, want);
        for e in &entries {
            assert_eq!(e.top_logprobs.len(), 20);
            assert!(e.top_logprobs.iter().all(|t| t.id.is_some()));
        }
        // Entry 0 is "phone", forced although it is not in the top 20.
        assert_eq!(entries[0].token, "phone");
        assert!(entries[0].top_logprobs.iter().all(|t| t.id != Some(4689)));
    }

    #[test]
    fn forced_id_mismatch_fails_and_names_the_position() {
        let mut scored = fixture_scored("ascii_tokenize", "ascii_forced");
        scored[2] += 1;
        let err = parse_forced_response(&forced_case("ascii_forced")["response"], &scored)
            .unwrap_err()
            .to_string();
        assert!(err.contains("position 2"), "{err}");
        assert!(err.contains("id 41674"), "{err}");
    }

    #[test]
    fn forced_token_ending_mid_character_fails_on_the_entry_count() {
        // U+1D538 spans three tokens; the two that end mid-character get no
        // entry, so the server returns 6 entries for K = 8.
        let scored = fixture_scored("non_ascii_tokenize", "non_ascii_forced");
        let err = parse_forced_response(&forced_case("non_ascii_forced")["response"], &scored)
            .unwrap_err()
            .to_string();
        assert!(err.contains("6 entries for 8 forced tokens"), "{err}");
    }

    #[test]
    fn forced_response_without_completion_probabilities_fails() {
        let err = parse_forced_response(&serde_json::json!({"content": "x"}), &[1])
            .unwrap_err()
            .to_string();
        assert!(err.contains("completion_probabilities"), "{err}");
    }

    fn passage(text: &str, c: u32, k: u32) -> ForcedPassage {
        ForcedPassage {
            text: text.to_string(),
            context_tokens: c,
            scored_tokens: k,
        }
    }

    fn corpus_line(c: u32, k: u32) -> String {
        serde_json::to_string(&passage("some text", c, k)).unwrap()
    }

    #[test]
    fn corpus_with_lines_disagreeing_on_k_is_refused() {
        let corpus = [corpus_line(128, 64), corpus_line(128, 32)].join("\n");
        let err = load_forced_corpus(&corpus, None).unwrap_err().to_string();
        assert!(err.contains("line 2"), "{err}");
        assert!(err.contains("same C and K"), "{err}");
    }

    #[test]
    fn corpus_with_lines_disagreeing_on_c_is_refused() {
        let corpus = [corpus_line(128, 64), corpus_line(127, 64)].join("\n");
        assert!(load_forced_corpus(&corpus, None).is_err());
    }

    #[test]
    fn max_tokens_other_than_k_is_refused() {
        let corpus = corpus_line(128, 64);
        let err = load_forced_corpus(&corpus, Some(1))
            .unwrap_err()
            .to_string();
        assert!(err.contains("max_tokens = 1"), "{err}");
        assert!(load_forced_corpus(&corpus, Some(64)).is_ok());
        assert!(load_forced_corpus(&corpus, None).is_ok());
    }

    #[test]
    fn corpus_line_that_does_not_parse_is_refused() {
        for bad in [
            "not json",
            r#"{"text":"t","context_tokens":1}"#,
            r#"{"text":"t","context_tokens":1,"scored_tokens":1,"extra":0}"#,
        ] {
            let corpus = [corpus_line(1, 1), bad.to_string()].join("\n");
            let err = load_forced_corpus(&corpus, None).unwrap_err().to_string();
            assert!(err.contains("line 2"), "{bad}: {err}");
        }
    }

    #[test]
    fn corpus_with_zero_context_tokens_is_refused() {
        let err = load_forced_corpus(&corpus_line(0, 64), None)
            .unwrap_err()
            .to_string();
        assert!(err.contains("context_tokens must be at least 1"), "{err}");
        assert!(load_forced_corpus(&corpus_line(1, 64), None).is_ok());
    }

    #[test]
    fn empty_corpus_is_refused() {
        assert!(load_forced_corpus("\n\n", None).is_err());
    }

    #[test]
    fn forced_record_ends_with_mode() {
        let record = LogprobRecord {
            prompt_index: 0,
            prompt: "p".into(),
            tokens: Vec::new(),
            context_tokens: Some(2),
            scored_tokens: Some(1),
            scored_ids: Some(vec![5]),
            mode: LogprobsMode::Forced,
        };
        let line = serde_json::to_string(&record).unwrap();
        assert!(line.ends_with(r#","mode":"forced"}"#), "{line}");
        assert!(
            line.contains(r#""context_tokens":2,"scored_tokens":1,"scored_ids":[5]"#),
            "{line}"
        );
        let back: LogprobRecord = serde_json::from_str(&line).unwrap();
        assert_eq!(back.mode, LogprobsMode::Forced);
        assert_eq!(back.scored_ids, Some(vec![5]));
    }

    #[test]
    fn chat_record_omits_forced_fields_and_ends_with_mode() {
        let line = r#"{"prompt_index":0,"prompt":"p","tokens":[],"mode":"chat"}"#;
        let r: LogprobRecord = serde_json::from_str(line).unwrap();
        assert_eq!(serde_json::to_string(&r).unwrap(), line);
    }

    /// Mocks llama-server's `/tokenize` (exact body) returning `ids`, and
    /// `/completion` (exact body `completion_body`) returning
    /// `completion_resp`, expected `completion_hits` times.
    async fn mock_forced(
        server: &mut mockito::ServerGuard,
        text: &str,
        ids: &[u32],
        completion_body: serde_json::Value,
        completion_resp: serde_json::Value,
        completion_hits: usize,
    ) -> (mockito::Mock, mockito::Mock) {
        let tokenize = server
            .mock("POST", "/tokenize")
            .match_body(mockito::Matcher::Json(serde_json::json!({
                "content": text,
                "add_special": true,
            })))
            .with_body(serde_json::json!({ "tokens": ids }).to_string())
            .expect(1)
            .create_async()
            .await;
        let completion = server
            .mock("POST", "/completion")
            .match_body(mockito::Matcher::Json(completion_body))
            .with_body(completion_resp.to_string())
            .expect(completion_hits)
            .create_async()
            .await;
        (tokenize, completion)
    }

    fn forced_entry(id: u32) -> serde_json::Value {
        serde_json::json!({
            "id": id, "token": format!("t{id}"), "bytes": [116], "logprob": -0.5,
            "top_logprobs": [
                {"id": id, "token": format!("t{id}"), "bytes": [116], "logprob": -0.5},
                {"id": 999, "token": "z", "bytes": [122], "logprob": -1.5},
            ],
        })
    }

    #[tokio::test]
    async fn forced_capture_sends_the_exact_bodies_and_records_the_passage() {
        let mut server = mockito::Server::new_async().await;
        let (tokenize, completion) = mock_forced(
            &mut server,
            "a passage",
            &[11, 12, 13, 14, 21, 22, 23, 30],
            serde_json::json!({
                "prompt": [11, 12, 13, 14],
                "n_predict": 3,
                "temperature": 0.0,
                "n_probs": 20,
                "grammar": "root ::= <[21]> <[22]> <[23]>",
                "cache_prompt": false,
            }),
            serde_json::json!({
                "content": "x",
                "completion_probabilities": [forced_entry(21), forced_entry(22), forced_entry(23)],
            }),
            1,
        )
        .await;
        let client = mock_client(&server);
        let record = capture_forced(&client, 3, &passage("a passage", 4, 3), 20)
            .await
            .unwrap();
        tokenize.assert_async().await;
        completion.assert_async().await;
        assert_eq!(record.prompt_index, 3);
        assert_eq!(record.prompt, "a passage");
        assert_eq!(record.mode, LogprobsMode::Forced);
        assert_eq!(record.context_tokens, Some(4));
        assert_eq!(record.scored_tokens, Some(3));
        assert_eq!(record.scored_ids, Some(vec![21, 22, 23]));
        let ids: Vec<Option<u32>> = record.tokens.iter().map(|t| t.id).collect();
        assert_eq!(ids, [Some(21), Some(22), Some(23)]);
        assert_eq!(record.tokens[1].top_logprobs[1].id, Some(999));
        let line = serde_json::to_string(&record).unwrap();
        assert!(line.ends_with(r#","mode":"forced"}"#), "{line}");
    }

    #[tokio::test]
    async fn forced_capture_of_the_fixture_passage() {
        // The fixture's tokenize and forced responses, served for the
        // fixture's passage: the request llm-perf sends must equal the one
        // recorded (apart from `temperature` written as 0.0).
        let tok = forced_case("ascii_tokenize");
        let forced = forced_case("ascii_forced");
        let text = tok["request"]["content"].as_str().unwrap();
        let ids: Vec<u32> = serde_json::from_value(tok["response"]["tokens"].clone()).unwrap();
        let mut want = forced["request"].clone();
        want["temperature"] = serde_json::json!(0.0);
        let mut server = mockito::Server::new_async().await;
        let (tokenize, completion) =
            mock_forced(&mut server, text, &ids, want, forced["response"].clone(), 1).await;
        let client = mock_client(&server);
        let record = capture_forced(&client, 0, &passage(text, 21, 8), 20)
            .await
            .unwrap();
        tokenize.assert_async().await;
        completion.assert_async().await;
        assert_eq!(record.tokens.len(), 8);
        assert_eq!(record.scored_ids.as_deref(), Some(&ids[21..29]));
    }

    #[tokio::test]
    async fn forced_passage_shorter_than_c_plus_k_fails_before_completion() {
        let mut server = mockito::Server::new_async().await;
        let (tokenize, completion) = mock_forced(
            &mut server,
            "short",
            &[1, 2, 3, 4, 5],
            serde_json::json!({}),
            serde_json::json!({}),
            0,
        )
        .await;
        let client = mock_client(&server);
        let err = capture_forced(&client, 9, &passage("short", 4, 3), 20)
            .await
            .unwrap_err()
            .to_string();
        tokenize.assert_async().await;
        completion.assert_async().await;
        assert!(err.contains("passage 9 has 5 tokens"), "{err}");
    }

    #[tokio::test]
    async fn forced_capture_id_mismatch_is_an_error() {
        let mut server = mockito::Server::new_async().await;
        let (_tokenize, completion) = mock_forced(
            &mut server,
            "p",
            &[1, 2, 21, 22, 23],
            serde_json::json!({
                "prompt": [1, 2],
                "n_predict": 3,
                "temperature": 0.0,
                "n_probs": 5,
                "grammar": "root ::= <[21]> <[22]> <[23]>",
                "cache_prompt": false,
            }),
            serde_json::json!({
                "completion_probabilities": [forced_entry(21), forced_entry(22), forced_entry(24)],
            }),
            1,
        )
        .await;
        let client = mock_client(&server);
        let err = capture_forced(&client, 1, &passage("p", 2, 3), 5)
            .await
            .unwrap_err();
        completion.assert_async().await;
        let msg = format!("{err:#}");
        assert!(msg.contains("passage 1"), "{msg}");
        assert!(msg.contains("position 2"), "{msg}");
    }

    #[tokio::test]
    async fn capture_prompt_refuses_forced_mode() {
        let server = mockito::Server::new_async().await;
        let client = mock_client(&server);
        assert!(
            capture_prompt(&client, LogprobsMode::Forced, 0, "p", None, 5)
                .await
                .is_err()
        );
    }
}
