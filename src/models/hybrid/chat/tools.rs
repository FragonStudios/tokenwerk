use crate::server::chat::{Message, Part, Piece, Segment, spaced};
use serde_json::{Map, Value};
use std::collections::{HashMap, HashSet};

pub(super) const CALL: &str = "<tool_call>";
pub(super) const CALLED: &str = "</tool_call>";

const FORMAT: &str = r#"</tools>

If you choose to call a function ONLY reply in the following format with NO suffix:

<tool_call>
<function=example_function_name>
<parameter=example_parameter_1>
value_1
</parameter>
<parameter=example_parameter_2>
This is the value for the second parameter
that can span
multiple lines
</parameter>
</function>
</tool_call>

<IMPORTANT>
Reminder:
- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags
- Required parameters MUST be specified
- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after
- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls
</IMPORTANT>"#;

fn valid(name: &str) -> bool {
    !name.is_empty()
        && !name.contains(['<', '>', '='])
        && !name.contains(|c: char| c.is_control() || c.is_whitespace())
}

fn parameters(schema: &Value) -> Result<(), String> {
    if !schema.is_object() || schema.get("type").is_some_and(|ty| ty != "object") {
        return Err("tool parameters must be a JSON schema for an object".into());
    }
    if let Some(properties) = schema.get("properties") {
        let properties = properties
            .as_object()
            .ok_or("tool properties must be an object")?;
        for (key, prop) in properties {
            if !valid(key) || !(prop.is_boolean() || prop.is_object()) {
                return Err("invalid tool parameter name or schema".into());
            }
        }
    }
    if let Some(required) = schema.get("required") {
        let keys = required.as_array().ok_or("required must be an array")?;
        if !keys.iter().all(|k| k.as_str().is_some_and(valid)) {
            return Err("required tool parameters must have valid names".into());
        }
    }
    Ok(())
}

pub(super) fn describe(tools: &[Value], system: &mut String) -> Result<(), String> {
    if tools.is_empty() {
        return Ok(());
    }
    if !system.is_empty() {
        system.push_str("\n\n");
    }
    system.push_str("# Tools\n\nYou have access to the following functions:\n\n<tools>\n");
    let mut names = HashSet::new();
    for tool in tools {
        let f = &tool["function"];
        let name = f["name"]
            .as_str()
            .filter(|n| valid(n))
            .ok_or("invalid tool function name")?;
        if tool["type"] != "function" || !names.insert(name) {
            return Err("tools must be functions with distinct names".into());
        }
        if let Some(schema) = f.get("parameters") {
            parameters(schema)?;
        }
        system.push_str(&spaced(tool)?);
        system.push('\n');
    }
    system.push_str(FORMAT);
    Ok(())
}

fn write_arguments(arguments: &str, body: &mut String) -> Result<(), String> {
    if arguments.trim().is_empty() {
        return Ok(());
    }
    let args: Map<String, Value> =
        serde_json::from_str(arguments).map_err(|_| "tool call arguments must be a JSON object")?;
    for (name, value) in args {
        if !valid(&name) {
            return Err("invalid tool parameter name".into());
        }
        let text = match value {
            Value::String(s) => s,
            value => spaced(&value)?,
        };
        body.push_str(&format!("<parameter={name}>\n{text}\n</parameter>\n"));
    }
    Ok(())
}

pub(super) fn history(message: &Message, out: &mut Vec<Segment>) -> Result<(), String> {
    for (index, call) in message.calls.iter().enumerate() {
        if !valid(&call.name) {
            return Err("invalid tool function name".into());
        }
        if index > 0 {
            out.push(Segment::Text("\n".into()));
        } else if !message.content.trim().is_empty() {
            out.push(Segment::Text("\n\n".into()));
        }
        let mut body = format!("\n<function={}>\n", call.name);
        write_arguments(&call.arguments, &mut body)?;
        body.push_str("</function>\n");
        out.extend([
            Segment::Control(CALL),
            Segment::Text(body),
            Segment::Control(CALLED),
        ]);
    }
    Ok(())
}

fn declares(schema: &Value, kind: &str) -> bool {
    let ty = &schema["type"];
    ty == kind
        || ty
            .as_array()
            .is_some_and(|types| types.iter().any(|t| t == kind))
}

fn property<'a>(schema: &'a Value, key: &str) -> &'a Value {
    schema["properties"]
        .get(key)
        .unwrap_or(&schema["additionalProperties"])
}

fn matches_object(map: &Map<String, Value>, schema: &Value) -> bool {
    schema["required"].as_array().is_none_or(|keys| {
        keys.iter()
            .all(|k| k.as_str().is_some_and(|name| map.contains_key(name)))
    }) && map
        .iter()
        .all(|(key, v)| matches_schema(v, property(schema, key)))
}

fn matches_type(value: &Value, schema: &Value) -> bool {
    match value {
        Value::Null => declares(schema, "null"),
        Value::Bool(_) => declares(schema, "boolean"),
        Value::Number(n) => {
            declares(schema, "number")
                || (declares(schema, "integer") && (n.is_i64() || n.is_u64()))
        }
        Value::String(_) => declares(schema, "string"),
        Value::Array(_) => declares(schema, "array"),
        Value::Object(_) => declares(schema, "object"),
    }
}

fn matches_schema(value: &Value, schema: &Value) -> bool {
    if !schema.is_object() {
        return schema.is_null() || schema == true;
    }
    if (schema.get("type").is_some() && !matches_type(value, schema))
        || schema.get("const").is_some_and(|c| c != value)
        || schema["enum"]
            .as_array()
            .is_some_and(|set| !set.contains(value))
    {
        return false;
    }
    match value {
        Value::Array(items) => schema
            .get("items")
            .is_none_or(|item| items.iter().all(|v| matches_schema(v, item))),
        Value::Object(map) => matches_object(map, schema),
        _ => true,
    }
}

fn argument(text: &str, schema: &Value) -> Value {
    if text == "null" && declares(schema, "null") {
        return Value::Null;
    }
    if declares(schema, "string") {
        return Value::String(text.into());
    }
    serde_json::from_str(text).unwrap_or_else(|_| Value::String(text.into()))
}

fn parse(body: &str, functions: &HashMap<String, Value>) -> Option<(String, String)> {
    let inner = body
        .trim()
        .strip_prefix("<function=")?
        .strip_suffix("</function>")?;
    let (name, mut params) = inner.split_once('>')?;
    let schema = functions.get(name)?;
    let mut args = Map::new();
    while !params.trim_start().is_empty() {
        let parameter = params.trim_start().strip_prefix("<parameter=")?;
        let (key, rest) = parameter.split_once('>')?;
        if !valid(key) || args.contains_key(key) {
            return None;
        }
        let (raw, next) = rest.split_once("</parameter>")?;
        if raw.contains(CALL) || raw.contains("<parameter=") || raw.contains("</function>") {
            return None;
        }
        let raw = raw
            .strip_prefix("\r\n")
            .or_else(|| raw.strip_prefix('\n'))
            .unwrap_or(raw);
        let raw = raw
            .strip_suffix("\r\n")
            .or_else(|| raw.strip_suffix('\n'))
            .unwrap_or(raw);
        args.insert(key.into(), argument(raw, property(schema, key)));
        params = next;
    }
    let args = Value::Object(args);
    matches_schema(&args, schema).then(|| (name.into(), args.to_string()))
}

pub(super) struct Calls {
    functions: HashMap<String, Value>,
    pending: Option<String>,
}

impl Calls {
    pub(super) fn new(tools: &[Value]) -> Self {
        let functions = tools
            .iter()
            .filter_map(|tool| {
                let f = &tool["function"];
                Some((f["name"].as_str()?.to_owned(), f["parameters"].clone()))
            })
            .collect();
        Self {
            functions,
            pending: None,
        }
    }

    pub(super) fn begin(&mut self) -> bool {
        if self.functions.is_empty() {
            return false;
        }
        self.pending = Some(String::new());
        true
    }

    pub(super) fn read(&mut self, piece: &Piece) -> Option<Vec<Part>> {
        if matches!(piece, Piece::Control(CALLED)) {
            let body = self.pending.take()?;
            return Some(match parse(&body, &self.functions) {
                Some((name, args)) => vec![Part::Call(name), Part::Arguments(args)],
                None => vec![Part::Content(format!("{CALL}{body}{CALLED}"))],
            });
        }
        let (Piece::Control(text) | Piece::Text(text)) = piece;
        self.pending.as_mut()?.push_str(text);
        Some(Vec::new())
    }

    pub(super) fn end(&mut self) -> Vec<Part> {
        match self.pending.take() {
            Some(body) => vec![Part::Content(format!("{CALL}{body}"))],
            None => Vec::new(),
        }
    }
}

#[test]
fn parameter_values_round_trip_through_history() {
    let schema = serde_json::json!({
        "type":"object",
        "required":["label","options"],
        "properties":{
            "label":{"type":["string","null"]},
            "optional":{"type":["string","null"]},
            "options":{"type":"object","additionalProperties":{"type":"boolean"}},
            "ids":{"type":"array","items":{"type":"integer"}},
            "version":{"const":1}
        },
        "additionalProperties":false
    });
    let functions = HashMap::from([("inspect".to_owned(), schema)]);
    let args = serde_json::json!({"label":"001\nZürich\n","optional":null,"options":{"all":true},"ids":[1,2],"version":1});
    let mut body = "<function=inspect>\n".to_owned();
    write_arguments(&args.to_string(), &mut body).unwrap();
    body.push_str("</function>");
    let (name, json) = parse(&body, &functions).unwrap();
    assert_eq!(name, "inspect");
    assert_eq!(serde_json::from_str::<Value>(&json).unwrap(), args);
    assert!(parse(&body.replace("true", "1"), &functions).is_none());
    assert!(parse(&body.replace("\n1\n", "\n2\n"), &functions).is_none());
}
