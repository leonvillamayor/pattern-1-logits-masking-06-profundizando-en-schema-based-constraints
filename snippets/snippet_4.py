import jsonschema

SCHEMA = {
    "type": "object",
    "properties": {
        "sentiment": {"enum": ["pos", "neg", "neu"]},
        "score":    {"type": "number", "minimum": 0, "maximum": 1},
        "reason":   {"type": "string", "minLength": 5}
    },
    "required": ["sentiment", "score"]
}
validator = jsonschema.Draft7Validator(SCHEMA)

def is_prefix_valid(prefix: str) -> bool:
    try:
        # parsea hasta donde se pueda; True si no hay errores fatales
        partial = json_partial_parse(prefix)  # proyecto propio o json_repair
        return len(validator.iter_errors(partial)) == 0
    except IncompleteJSON:
        return True  # todavía no hay suficiente para decidir