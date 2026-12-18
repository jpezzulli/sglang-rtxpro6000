//! Responses tool declarations, mapped onto the chat function-call path.
//!
//! The chat core has one flat name space and one argument shape, so two
//! Responses tool types need a derivation here: a `namespace` member becomes a
//! flat function under a derived spelling, and a `custom` (freeform) tool becomes
//! a function taking one `input` string. The spelling table, the shim, and the
//! payload (un)escaping follow the local Python reference
//! (`python/sglang/srt/entrypoints/openai/responses_adapters.py`), because
//! prompt, named `tool_choice`, parsed calls and replayed history all have to
//! agree on one name.

use std::collections::{HashMap, HashSet};

use serde_json::{Map, Value, json};

use super::Failure;

/// The one property a custom (freeform) tool call carries.
const INPUT_KEY: &str = "input";

/// The generic MCP naming convention: server, two underscores, tool.
const IDENTITY_SEPARATOR: &str = "__";

/// What a declared leaf is callable as, once it reaches the model.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum ToolKind {
    Function,
    Custom,
}

impl ToolKind {
    /// Python's `{type.capitalize()} tools must include a name.`
    fn label(self) -> &'static str {
        match self {
            Self::Function => "Function",
            Self::Custom => "Custom",
        }
    }
}

/// A tool as the client names it: `name` plus the `namespace` it was declared
/// under (`None` for an ordinary flat tool).
#[derive(Clone, PartialEq, Eq, Hash)]
pub(super) struct WireIdentity {
    pub(super) namespace: Option<String>,
    pub(super) name: String,
}

impl WireIdentity {
    /// Python's sort key for one identity: flat before namespaced, then by
    /// namespace and name, so the table never depends on arrival order.
    fn order(&self) -> (bool, &str, &str) {
        (
            self.namespace.is_some(),
            self.namespace.as_deref().unwrap_or_default(),
            &self.name,
        )
    }
}

/// One callable leaf of the request's inventory: a flat tool, or one member of a
/// namespace, already carrying what the chat core needs to advertise it.
pub(super) struct Declaration {
    pub(super) identity: WireIdentity,
    pub(super) kind: ToolKind,
    pub(super) parameters: Value,
    /// A description already folded as the model is shown it: namespace text,
    /// tool text, then (for a custom tool) its input format.
    pub(super) description: Option<String>,
    pub(super) strict: Option<Value>,
}

/// Python's `_escape_part`: escape everything a derived spelling can be split
/// back apart on, `%` first, so the derivation stays injective even for names
/// that already contain literal escapes.
fn escape_part(value: &str) -> String {
    value
        .replace("%", "%25")
        .replace(".", "%2E")
        .replace(IDENTITY_SEPARATOR, "%5F%5F")
}

/// Python's `identity_spelling`. Level 0 is the generic convention; a contested
/// level-0 spelling escalates to the escaped `namespace.leaf` form and then
/// re-escapes per level, so every level denotes exactly one identity.
fn identity_spelling(name: &str, namespace: Option<&str>, level: u32) -> String {
    if level == 0 {
        return match namespace {
            None => name.to_owned(),
            Some(namespace) => format!("{namespace}{IDENTITY_SEPARATOR}{name}"),
        };
    }
    let mut spelling = escape_part(name);
    if let Some(namespace) = namespace {
        spelling = format!("{}.{}", escape_part(namespace), spelling);
    }
    for _ in 1..level {
        spelling = escape_part(&spelling);
    }
    spelling
}

/// The bindings between the identities the client sends and the one flat name the
/// model is shown and calls back.
///
/// Callables claim spellings first (flat declarations before namespace members,
/// so an ordinary name survives no matter what a namespace flattens to), and a
/// replayed call for a tool this request no longer declares lands in a spelling
/// left over — history-only, so retired tools cannot collapse onto one shared
/// name and cannot become callable again by appearing in a transcript.
#[derive(Clone, Default)]
pub(super) struct ToolIdentities {
    declared: HashSet<WireIdentity>,
    kinds: HashMap<String, ToolKind>,
    wire_of_name: HashMap<String, WireIdentity>,
    name_of_wire: HashMap<WireIdentity, String>,
}

impl ToolIdentities {
    /// Python's `ToolIdentities(declarations, replayed)`.
    pub(super) fn new(
        declarations: &[Declaration],
        replayed: impl IntoIterator<Item = WireIdentity>,
    ) -> Self {
        let mut table = Self::default();
        let mut callables: Vec<&Declaration> = declarations.iter().collect();
        callables.sort_by(|left, right| left.identity.order().cmp(&right.identity.order()));
        let declared: HashSet<&WireIdentity> = declarations
            .iter()
            .map(|declaration| &declaration.identity)
            .collect();
        let mut retired: Vec<WireIdentity> = replayed
            .into_iter()
            .filter(|identity| !declared.contains(identity))
            .collect();
        retired.sort_by(|left, right| left.order().cmp(&right.order()));
        retired.dedup();
        // Two passes over identity-keyed sets: the order an inventory or a
        // history arrived in never changes a spelling.
        for (identity, kind) in callables
            .iter()
            .map(|declaration| (&declaration.identity, Some(declaration.kind)))
            .chain(retired.iter().map(|identity| (identity, None)))
        {
            let mut level = 0;
            let mut spelling =
                identity_spelling(&identity.name, identity.namespace.as_deref(), level);
            while table.wire_of_name.contains_key(&spelling) {
                level += 1;
                spelling = identity_spelling(&identity.name, identity.namespace.as_deref(), level);
            }
            table
                .wire_of_name
                .insert(spelling.clone(), identity.clone());
            table
                .name_of_wire
                .insert(identity.clone(), spelling.clone());
            if let Some(kind) = kind {
                table.declared.insert(identity.clone());
                table.kinds.insert(spelling, kind);
            }
        }
        table
    }

    /// The spelling bound to one identity. An identity this table never learned
    /// still renders deterministically and cannot take a spelling something else
    /// already holds (Python's `model_name`): it is looked up, not claimed.
    pub(super) fn model_name(&self, name: &str, namespace: Option<&str>) -> String {
        let wire = WireIdentity {
            namespace: namespace.map(str::to_owned),
            name: name.to_owned(),
        };
        if let Some(spelling) = self.name_of_wire.get(&wire) {
            return spelling.clone();
        }
        let mut level = 0;
        let mut spelling = identity_spelling(name, namespace, level);
        while self.wire_of_name.contains_key(&spelling) {
            level += 1;
            spelling = identity_spelling(name, namespace, level);
        }
        spelling
    }

    /// A tool the request declared callable under this identity.
    pub(super) fn declares(&self, name: &str, namespace: Option<&str>) -> bool {
        self.declared.contains(&WireIdentity {
            namespace: namespace.map(str::to_owned),
            name: name.to_owned(),
        })
    }

    /// The client-facing identity behind a model-emitted name, or `None` when
    /// this request never declared that tool callable: no identity is guessed out
    /// of a string, and a name that only survives in history routes nowhere.
    pub(super) fn wire_identity(&self, model_name: &str) -> Option<&WireIdentity> {
        self.kinds
            .get(model_name)
            .and_then(|_| self.wire_of_name.get(model_name))
    }

    /// Whether a model-emitted name is a custom tool's shim.
    pub(super) fn is_custom(&self, model_name: &str) -> bool {
        self.kinds.get(model_name) == Some(&ToolKind::Custom)
    }

    /// Python's `_response_tools_to_chat_tools` over an expanded inventory: every
    /// callable leaf as one flat chat function tool, under its bound spelling.
    pub(super) fn chat_tools(&self, declarations: &[Declaration]) -> Vec<Value> {
        declarations
            .iter()
            .map(|declaration| {
                let mut function = Map::new();
                function.insert(
                    "name".into(),
                    json!(self.model_name(
                        &declaration.identity.name,
                        declaration.identity.namespace.as_deref(),
                    )),
                );
                for (key, value) in [
                    (
                        "description",
                        declaration.description.as_ref().map(|text| json!(text)),
                    ),
                    ("strict", declaration.strict.clone()),
                ] {
                    if let Some(value) = value {
                        function.insert(key.into(), value);
                    }
                }
                function.insert("parameters".into(), declaration.parameters.clone());
                json!({"type": "function", "function": Value::Object(function)})
            })
            .collect()
    }
}

/// Python's `custom_tool_parameters`: the freeform payload as one string.
fn custom_tool_parameters() -> Value {
    json!({
        "type": "object",
        "properties": {
            INPUT_KEY: {"type": "string", "description": "The freeform text payload for this tool."}
        },
        "required": [INPUT_KEY],
        "additionalProperties": false,
    })
}

/// Python's `custom_tool_description`: fold a custom tool's description and its
/// input format into one blob. A `grammar` format is described to the model
/// rather than enforced by the grammar backend — the payload rides inside the
/// model's own tool-call envelope, so constrained decoding cannot be scoped to
/// it.
fn custom_tool_description(description: Option<&str>, format: Option<&Value>) -> Option<String> {
    let mut parts: Vec<String> = Vec::new();
    if let Some(description) = description.filter(|text| !text.is_empty()) {
        parts.push(description.to_owned());
    }
    if let Some(format) = format.filter(|format| format["type"] == "grammar") {
        let syntax = format["syntax"].as_str().unwrap_or("lark");
        let definition = format["definition"].as_str().unwrap_or("");
        parts.push(format!(
            "The payload must conform to this {syntax} grammar:\n{definition}"
        ));
    }
    (!parts.is_empty()).then(|| parts.join("\n\n"))
}

/// One callable leaf as declared: `{"type","name",…}`, or a namespace member
/// paired with the namespace it came from.
fn declaration(
    kind: &str,
    tool: &Value,
    namespace: Option<&str>,
    namespace_description: Option<&str>,
) -> Result<Declaration, Failure> {
    let kind = match kind {
        "function" => ToolKind::Function,
        "custom" => ToolKind::Custom,
        other => {
            return Err(Failure::bad(
                format!("namespace entries must be function or custom tools, got {other:?}"),
                Some("tools"),
            ));
        }
    };
    let name = tool
        .get("name")
        .and_then(Value::as_str)
        .filter(|name| !name.is_empty())
        .ok_or_else(|| {
            Failure::bad(
                format!("{} tools must include a name.", kind.label()),
                Some("tools"),
            )
        })?;
    let description = {
        // The namespace's own text leads, so a member reads the same wherever it
        // was flattened, and a tool with no text anywhere stays absent rather
        // than an empty description (Python's `expand_tool_namespaces`).
        let texts = [
            namespace_description,
            tool.get("description").and_then(Value::as_str),
        ]
        .into_iter()
        .flatten()
        .filter(|text| !text.is_empty())
        .map(str::to_owned)
        .collect::<Vec<_>>();
        let folded = (!texts.is_empty()).then(|| texts.join("\n\n"));
        match kind {
            ToolKind::Function => folded,
            // A custom tool's own format rides along in that same blob.
            ToolKind::Custom => custom_tool_description(folded.as_deref(), tool.get("format")),
        }
    };
    let parameters = match kind {
        // Python defaults an omitted `parameters` to an empty object schema so
        // the parser still has something to constrain.
        ToolKind::Function => tool
            .get("parameters")
            .filter(|parameters| !parameters.is_null())
            .cloned()
            .unwrap_or_else(|| json!({"type": "object", "properties": {}})),
        ToolKind::Custom => custom_tool_parameters(),
    };
    Ok(Declaration {
        identity: WireIdentity {
            namespace: namespace.map(str::to_owned),
            name: name.to_owned(),
        },
        kind,
        parameters,
        description,
        strict: tool.get("strict").cloned().filter(|value| !value.is_null()),
    })
}

/// Python's `tool_identities` input: the request's declared inventory as callable
/// leaves. `function` / `custom` / `namespace` are callable here; a hosted tool
/// (`web_search`, …) has nothing to execute against, so it is refused by name
/// rather than quietly dropped from the model's inventory.
pub(super) fn declared_tools(tools: Option<&Value>) -> Result<Vec<Declaration>, Failure> {
    // Absent or null reads as "no tools"; anything else that is not a list is a
    // request this layer cannot honour, not an empty inventory by accident.
    let Some(tools) = tools.filter(|tools| !tools.is_null()) else {
        return Ok(vec![]);
    };
    let Value::Array(tools) = tools else {
        return Err(Failure::bad(
            "tools must be an array of tool objects",
            Some("tools"),
        ));
    };
    let mut declarations = Vec::with_capacity(tools.len());
    let mut seen: HashSet<WireIdentity> = HashSet::new();
    for tool in tools {
        let kind = tool
            .get("type")
            .and_then(Value::as_str)
            .unwrap_or("function");
        if !matches!(kind, "function" | "custom" | "namespace") {
            return Err(Failure::bad(
                format!(
                    "tools of type {kind:?} are not supported; only function, custom and namespace tools are"
                ),
                Some("tools"),
            ));
        }
        if kind != "namespace" {
            let declaration = declaration(kind, tool, None, None)?;
            if !seen.insert(declaration.identity.clone()) {
                return Err(duplicate_tool(&declaration.identity));
            }
            declarations.push(declaration);
            continue;
        }
        let namespace = tool
            .get("name")
            .and_then(Value::as_str)
            .filter(|name| !name.is_empty())
            .ok_or_else(|| Failure::bad("a namespace tool needs a name", Some("tools")))?;
        let Some(Value::Array(members)) = tool.get("tools") else {
            return Err(Failure::bad(
                "a namespace tool needs a tools list",
                Some("tools"),
            ));
        };
        let namespace_description = tool.get("description").and_then(Value::as_str);
        for member in members {
            let kind = member
                .get("type")
                .and_then(Value::as_str)
                .unwrap_or("function");
            let declaration = declaration(kind, member, Some(namespace), namespace_description)?;
            if !seen.insert(declaration.identity.clone()) {
                return Err(duplicate_tool(&declaration.identity));
            }
            declarations.push(declaration);
        }
    }
    Ok(declarations)
}

fn duplicate_tool(identity: &WireIdentity) -> Failure {
    Failure::bad(
        match &identity.namespace {
            Some(namespace) => format!(
                "callable tool names must be unique within each inventory and namespace: {namespace}/{}",
                identity.name
            ),
            None => format!(
                "callable tool names must be unique within each inventory and namespace: {}",
                identity.name
            ),
        },
        Some("tools"),
    )
}

/// The wire identities replayed call items name, so a retired tool keeps a
/// spelling of its own without becoming callable again (Python's
/// `_replayed_tool_identities`). Only the client's own `name`/`namespace` pair is
/// read: history never declares a tool.
pub(super) fn replayed_identities(input: Option<&Value>) -> Vec<WireIdentity> {
    let Some(Value::Array(items)) = input else {
        return vec![];
    };
    let mut identities = Vec::new();
    let mut seen: HashSet<WireIdentity> = HashSet::new();
    for item in items {
        if !matches!(
            item.get("type").and_then(Value::as_str),
            Some("function_call") | Some("custom_tool_call")
        ) {
            continue;
        }
        let name = item.get("name").and_then(Value::as_str);
        let namespace = match item.get("namespace") {
            None | Some(Value::Null) => None,
            Some(Value::String(namespace)) => Some(namespace.as_str()),
            // A history item whose namespace is neither a string nor null names
            // no identity; the conversion that renders it refuses it.
            Some(_) => None,
        };
        let Some(name) = name.filter(|name| !name.is_empty()) else {
            continue;
        };
        let identity = WireIdentity {
            namespace: namespace.map(str::to_owned),
            name: name.to_owned(),
        };
        if seen.insert(identity.clone()) {
            identities.push(identity);
        }
    }
    identities
}

/// Python's `encode_custom_tool_input`: the freeform payload as the shim call's
/// arguments.
pub(super) fn encode_custom_tool_input(payload: &str) -> String {
    json!({ INPUT_KEY: payload }).to_string()
}

/// Python's `decode_custom_tool_input`: recover the payload from a completed
/// shim call's arguments. Falls back to the raw string so a model that ignored
/// the wrapper and emitted bare text still produces a usable call.
pub(super) fn decode_custom_tool_input(arguments: &str) -> String {
    match serde_json::from_str::<Value>(arguments) {
        Ok(Value::Object(object)) => {
            if let Some(Value::String(input)) = object.get(INPUT_KEY) {
                return input.clone();
            }
            if object.len() == 1
                && let Some(Value::String(only)) = object.values().next()
            {
                return only.clone();
            }
            arguments.to_owned()
        }
        _ => arguments.to_owned(),
    }
}

/// Whether a custom call's arguments ran out before the shim wrapper's JSON
/// reached its end. Only a buffer that could still become that wrapper counts, so
/// text that never opened an object stays the finished bare payload
/// `decode_custom_tool_input` reports.
pub(super) fn custom_input_is_truncated(arguments: &str) -> bool {
    if arguments.is_empty() {
        // An explicit empty fragment: the wrapper never arrived, so there is no
        // input here to report as a call.
        return true;
    }
    arguments.trim_start().starts_with('{')
        && serde_json::from_str::<Value>(arguments).is_err_and(|error| error.is_eof())
}

fn skip_space(buffer: &str, mut index: usize) -> usize {
    let bytes = buffer.as_bytes();
    while bytes
        .get(index)
        .is_some_and(|byte| matches!(byte, b' ' | b'\t' | b'\r' | b'\n'))
    {
        index += 1;
    }
    index
}

/// One complete JSON value at `index`, and where it ended — `raw_decode`, so
/// whatever follows (a partial value, more fields) is this function's caller's
/// business.
fn decode_value(buffer: &str, index: usize) -> Option<(Value, usize)> {
    let mut stream = serde_json::Deserializer::from_str(&buffer[index..]).into_iter::<Value>();
    let value = stream.next()?.ok()?;
    Some((value, index + stream.byte_offset()))
}

/// Python's `_payload_start`: the byte just past the opening quote of the payload
/// string, and only once every field before it has decoded in full. Searching for
/// a key substring would mistake a nested `input` field, or a later key's quotes
/// after a non-string payload, for the custom payload itself.
fn payload_start(buffer: &str) -> Option<usize> {
    let bytes = buffer.as_bytes();
    let mut index = skip_space(buffer, 0);
    if bytes.get(index) != Some(&b'{') {
        return None;
    }
    index = skip_space(buffer, index + 1);
    while index < buffer.len() {
        let (key, next) = decode_value(buffer, index)?;
        let Value::String(key) = key else {
            return None;
        };
        index = skip_space(buffer, next);
        if bytes.get(index) != Some(&b':') {
            return None;
        }
        index = skip_space(buffer, index + 1);
        if key == INPUT_KEY && bytes.get(index) == Some(&b'"') {
            return Some(index + 1);
        }
        let (_, next) = decode_value(buffer, index)?;
        index = skip_space(buffer, next);
        if bytes.get(index) != Some(&b',') {
            return None;
        }
        index = skip_space(buffer, index + 1);
    }
    None
}

const SIMPLE_ESCAPES: [(u8, &str); 8] = [
    (b'"', "\""),
    (b'\\', "\\"),
    (b'/', "/"),
    (b'b', "\u{8}"),
    (b'f', "\u{c}"),
    (b'n', "\n"),
    (b'r', "\r"),
    (b't', "\t"),
];

fn hex4(bytes: &[u8], index: usize) -> Option<u32> {
    let text = std::str::from_utf8(bytes.get(index..index + 4)?).ok()?;
    u32::from_str_radix(text, 16).ok()
}

/// Python's `_unicode_escape`: one `\uXXXX`, or a surrogate pair, and how many
/// bytes it took. A lone low surrogate ends the decodable prefix here — Python
/// keeps it as a surrogate code point, which a Rust `String` cannot hold.
fn unicode_escape(bytes: &[u8], index: usize) -> Option<(char, usize)> {
    let code = hex4(bytes, index + 2)?;
    if !(0xD800..=0xDBFF).contains(&code) {
        return char::from_u32(code).map(|ch| (ch, 6));
    }
    if bytes.get(index + 6..index + 8) != Some(&[b'\\', b'u'][..]) {
        return None;
    }
    let low = hex4(bytes, index + 8)?;
    if !(0xDC00..=0xDFFF).contains(&low) {
        return None;
    }
    Some((
        char::from_u32(0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00))?,
        12,
    ))
}

/// Python's `decode_custom_tool_input_prefix`: the longest fully decodable prefix
/// of the payload in a partial argument buffer. The chat parser hands arguments
/// out in fragments, so the payload un-escapes incrementally to keep
/// `custom_tool_call_input` deltas in step with the value the item finally
/// reports.
pub(super) fn decode_custom_tool_input_prefix(buffer: &str) -> String {
    let Some(start) = payload_start(buffer) else {
        return String::new();
    };
    let bytes = buffer.as_bytes();
    let mut out: Vec<u8> = Vec::new();
    let mut index = start;
    while index < bytes.len() {
        match bytes[index] {
            b'"' => break,
            b'\\' => {
                let Some(escape) = bytes.get(index + 1).copied() else {
                    break;
                };
                if let Some((_, decoded)) = SIMPLE_ESCAPES.iter().find(|(byte, _)| *byte == escape)
                {
                    out.extend_from_slice(decoded.as_bytes());
                    index += 2;
                    continue;
                }
                if escape != b'u' {
                    break;
                }
                // A `\u` whose four hex digits have not arrived yet is the same
                // incomplete escape as a split `\n`.
                if bytes.len() < index + 6 {
                    break;
                }
                let Some((ch, width)) = unicode_escape(bytes, index) else {
                    break;
                };
                out.extend_from_slice(ch.encode_utf8(&mut [0u8; 4]).as_bytes());
                index += width;
            }
            byte => {
                out.push(byte);
                index += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}
