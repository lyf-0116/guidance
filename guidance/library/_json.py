from json import loads as json_loads
from typing import Any, Mapping, Sequence, TypeAlias

import pydantic

from .._ast import JsonNode, LLGJsonCompileOptions, RuleNode
from .._grammar import capture, token_limit, with_temperature
from ._pydantic import pydantic_to_json_schema

JSONSchema: TypeAlias = bool | Mapping[str, Any]


class MissingRequiredFieldError(ValueError):
    """Raised when a generated object omits a schema-required (possibly nested) field."""


def collect_required_paths(schema: Mapping[str, Any], path: str = "$") -> list[str]:
    """Return JSON-path-like locations of every required field in `schema`.

    The grammar already constrains generation, but a request can still end early
    (e.g. an upstream EOS) leaving a nested layer unbuilt. Pre-computing the required
    paths lets the engine verify a completed capture and report the exact missing
    layer instead of letting an empty object flow downstream.
    """
    paths: list[str] = []
    if not isinstance(schema, Mapping):
        return paths

    if schema.get("type") == "object":
        properties = schema.get("properties", {})
        for field_name in schema.get("required", []):
            field_path = f"{path}.{field_name}"
            paths.append(field_path)
            child = properties.get(field_name)
            if isinstance(child, Mapping):
                paths.extend(collect_required_paths(child, field_path))
    elif schema.get("type") == "array":
        item_schema = schema.get("items")
        if isinstance(item_schema, Mapping):
            paths.extend(collect_required_paths(item_schema, f"{path}[]"))
    return paths


def find_missing_required_paths(instance: Any, required_paths: Sequence[str]) -> list[str]:
    """Return the pre-computed required paths that are absent from `instance`.

    Array indices are treated as wildcards: every element must satisfy the item
    schema's required paths.
    """
    missing: list[str] = []
    for required_path in required_paths:
        if not _path_present(instance, required_path.split(".")[1:]):
            missing.append(required_path)
    return missing


def _path_present(instance: Any, segments: list[str]) -> bool:
    if not segments:
        return True
    head, *rest = segments
    if head.endswith("[]"):
        key = head[:-2]
        if not isinstance(instance, Mapping) or key not in instance:
            return False
        items = instance[key]
        if not isinstance(items, list):
            return False
        return all(_path_present(item, rest) for item in items)
    if not isinstance(instance, Mapping) or head not in instance:
        return False
    return _path_present(instance[head], rest)


def json(
    name: str | None = None,
    *,
    schema: None | str | JSONSchema | type[pydantic.BaseModel] | pydantic.TypeAdapter[Any] = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    separators: tuple[str, str] | None = None,
    whitespace_flexible: bool = False,
    whitespace_pattern: str | None = None,
    lenient: bool = False,
    validate_required: bool = True,
):
    """Generate valid JSON according to the supplied JSON schema or `pydantic` model.

    Not all parts of `JSON schema <https://json-schema.org/>`_ are supported. Indeed some parts
    (such as bounds on numbers) cannot really be supported in the context of LLM generation.

    Using a JSON schema:

        >>> schema = ''{ "type": "object", "properties": { "a" : {"type": "integer"} } }'
        >>> schema_obj = json.loads(schema)
        >>> lm += json(name="generated_object", schema=schema_obj)
        >>> print(json.loads(lm["generated_object"]))
        { 'a' : 2 }

    Using a ``pydantic.BaseModel``:

        >>> class Schema(BaseModel):
        ...     b: bool
        >>> lm += json(name="generated_object", schema=Schema)
        >>> print(json.loads(lm["generated_object"]))
        { 'b' : False }

    Using a ``pydantic.TypeAdapter``:

        >>> schema = TypeAdapter(list[int])
        >>> lm += json(name="generated_object", schema=schema)
        >>> print(json.loads(lm["generated_object"]))
        [1, 2, 3]

    Parameters
    ----------

    name : str or None
        If this is not None then the the results of the generation will be saved as a variable on
        the Model object (so you can access the result as ``lm["var_name"]``).

    schema : Union[None, Mapping[str, Any], Type[pydantic.BaseModel], pydantic.TypeAdapter]
        One of:
            - None, in which case any valid JSON will be generated
            - A string representing a JSON schema which will be parsed using ``json.loads()``
            - A JSON schema object. This is a JSON schema string which has been passed to ``json.loads()``
            - A subclass of ``pydantic.BaseModel``
            - An instance of ``pydantic.TypeAdapter``

    validate_required : bool
        When True (the default) and `name` is provided, the generated JSON is checked
        against the schema's `required` fields after generation. If a required, possibly
        nested, layer is missing (for example because generation ended early and left an
        empty object), a `MissingRequiredFieldError` naming the missing path is raised
        instead of silently returning the incomplete object.
    """
    if schema is False:
        raise ValueError("Unsatisfiable schema: schema is false")
    elif schema is True:
        # Any valid JSON is acceptable
        schema = {}
    elif isinstance(schema, pydantic.TypeAdapter) or (
        isinstance(schema, type) and issubclass(schema, pydantic.BaseModel)
    ):
        schema = pydantic_to_json_schema(schema)
    elif isinstance(schema, str):
        from_str = json_loads(schema)
        if not isinstance(from_str, dict):
            raise ValueError("JSON schema string must be a JSON object (i.e. a dictionary)")
        schema = from_str

    if whitespace_pattern is not None:
        whitespace_flexible = True

    if separators is None:
        if whitespace_flexible or whitespace_pattern:
            separators = (",", ":")
        else:
            separators = (", ", ": ")

    if len(separators) != 2:
        raise ValueError("separators must be a tuple of (item_separator, key_separator)")
    item_separator, key_separator = separators

    llg_options = LLGJsonCompileOptions(
        whitespace_flexible=whitespace_flexible,
        whitespace_pattern=whitespace_pattern,
        item_separator=item_separator,
        key_separator=key_separator,
        coerce_one_of=True,
        lenient=lenient,
    )

    if isinstance(schema, Mapping):
        schema = dict(schema)
    elif schema is not None:
        raise TypeError(
            f"Invalid schema type: {type(schema)}. Expected None, a boolean, a JSON schema object, a pydantic model, or a pydantic TypeAdapter."
        )

    required_paths: tuple[str, ...] = ()
    if validate_required and name is not None and schema is not None:
        required_paths = tuple(collect_required_paths(schema))

    node = JsonNode(
        schema=schema,
        llg_options=llg_options,
        required_capture=name if required_paths else None,
        required_paths=required_paths,
    )

    VALIDATE = True
    if VALIDATE:
        # TODO: decide whether or not to keep this -- it lets us double check that llguidance can handle the schema which isn't necessarily
        # what we want, as llguidance may or may not be the backend we are using. That being said, it's sort of nice to get an exception when
        # you call `json` instead of waiting for generation to fail.
        node._llguidance_validate()

    rule = RuleNode(
        name=name or "json",
        value=node,
    )

    if temperature is not None:
        rule = with_temperature(rule, temperature)
    if max_tokens is not None:
        rule = token_limit(rule, max_tokens)
    if name is not None:
        rule = capture(rule, name)
    return rule
