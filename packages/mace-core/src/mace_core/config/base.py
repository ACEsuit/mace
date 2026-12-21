"""The config base: one file, validated once by pydantic, exported as a dict.

Everything the schema rejects, unknown keys included, is pydantic's
`ValidationError`; `ConfigError` is only for a file that cannot be read or
parsed. Nothing here knows about a command line: that is `cli`.
"""

import difflib
import json
import os
import tomllib
from collections.abc import Iterator, Mapping
from collections.abc import Set as AbstractSet
from pathlib import Path
from types import UnionType
from typing import (
    Annotated,
    Any,
    Literal,
    LiteralString,
    Self,
    Union,
    cast,
    get_args,
    get_origin,
)

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    SerializerFunctionWrapHandler,
    ValidationError,
    model_serializer,
)
from pydantic_core import ErrorDetails, InitErrorDetails, PydanticCustomError
from pydantic_core.core_schema import ErrorType

__all__ = [
    "BaseConfig",
    "ConfigError",
    "ConfigSection",
    "PositiveFiniteFloat",
    "read_config_file",
    "with_key_suggestions",
]

#: A setting that scales something and must be a usable number: greater than
#: zero and neither infinite nor NaN, which would train a NaN model.
PositiveFiniteFloat = Annotated[FiniteFloat, Field(gt=0)]


class ConfigError(ValueError):
    """A config file, or a command-line override (`cli`), that cannot be read or
    parsed. Schema errors are pydantic's."""


def read_config_file(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Parse one TOML, YAML or JSON config file, chosen by its (case-folded)
    extension, into a dict; an empty or comment-only file is `{}`. Raises
    `ConfigError` for an unknown extension, an unreadable file, a parse failure
    or a top level that is not a mapping."""
    path = Path(path)
    parsers = {
        ".toml": tomllib.loads,
        ".yaml": yaml.safe_load,
        ".yml": yaml.safe_load,
        ".json": json.loads,
    }
    parse = parsers.get(path.suffix.lower())
    if parse is None:
        raise ConfigError(
            f"cannot read config file {path}: unknown extension {path.suffix!r}; "
            "use .toml, .yaml, .yml or .json"
        )
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as error:
        raise ConfigError(f"cannot read config file {path}: {error}") from error
    try:
        document = parse(text)
    except (ValueError, yaml.YAMLError) as error:  # toml, json: ValueError
        raise ConfigError(f"cannot parse config file {path}: {error}") from error
    if document is None:  # YAML reads an empty or comment-only file as None
        return {}
    if not isinstance(document, dict):
        raise ConfigError(
            f"config file {path} must be a mapping of keys to values at the top "
            f"level, not {type(document).__name__}"
        )
    return document


class ConfigSection(BaseModel):
    """A node of a config tree: unknown keys are errors, and its attributes
    cannot be reassigned (a list or dict it holds is not protected). A change
    is a new validation, `from_dict` on an edited dict.

    Subclasses declare fields only. A subclass that would undo either rule, or
    hold what does not load back from the export (a set, an alias, an excluded
    or computed field, a plain `BaseModel`), is a `TypeError` when it is
    defined, or on `load` if a forward reference left it incomplete. Declare a
    forward-referenced class at module level: pydantic cannot resolve one
    local to a function.
    """

    # inf/nan as the JSON constants Infinity and NaN, not pydantic's default
    # null, which would turn a value into a different one.
    model_config = ConfigDict(extra="forbid", frozen=True, ser_json_inf_nan="constants")

    @model_serializer(mode="wrap")
    def _write_the_kind(self, handler: SerializerFunctionWrapHandler):
        """Write `kind` in every dump, one that leaves out unset fields too:
        it says which section of a union the other keys belong to, so the dump
        loads back.

        The return type is not annotated: pydantic would take the annotation
        for the section's JSON schema in place of its fields."""
        fields = handler(self)
        if "kind" in type(self).model_fields:
            return {"kind": dict(self)["kind"], **fields}
        return fields

    @classmethod
    def __pydantic_init_subclass__(cls, **kwargs: Any) -> None:
        super().__pydantic_init_subclass__(**kwargs)
        extra = cls.model_config.get("extra")
        if extra != "forbid":
            raise TypeError(
                f"{cls.__name__} sets extra={extra!r}; a section keeps "
                "extra='forbid' so an unknown key stays an error"
            )
        if not cls.model_config.get("frozen"):
            raise TypeError(
                f"{cls.__name__} sets frozen=False; a section stays frozen "
                "so a validated config is not changed behind the validation"
            )
        # A forward reference leaves the field types unknown for now;
        # `_check_schema` checks the section on load instead.
        if cls.__pydantic_complete__:
            _check_section_fields(cls)


def _types_in(annotation: Any) -> Iterator[type]:
    """Every class an annotation mentions, containers included."""
    outer = get_origin(annotation) or annotation
    if isinstance(outer, type):
        yield outer
    for argument in get_args(annotation):
        yield from _types_in(argument)


def _check_section_fields(section: type[ConfigSection]) -> None:
    """Refuse, with a `TypeError`, what pydantic allows on a field but a config
    section cannot have: a field that would not load back from the export, or
    a child that would ignore unknown keys."""
    if section.model_computed_fields:
        name = next(iter(section.model_computed_fields))
        raise TypeError(
            f"{section.__name__}.{name} is a computed field; it would not load back"
        )
    for name, field in section.model_fields.items():
        where = f"{section.__name__}.{name}"
        if field.alias or field.validation_alias or field.serialization_alias:
            raise TypeError(f"{where} has an alias; a config key is its field name")
        if field.exclude:
            raise TypeError(f"{where} is excluded from dumps; it would not load back")
        for held in _types_in(field.annotation):
            # Any set type, `set`, `frozenset` or an abstract one, dumps in an
            # order that varies between runs, so the export would not be stable.
            if issubclass(held, AbstractSet):
                raise TypeError(f"{where} is typed as a set; order varies. Use a list")
            if issubclass(held, BaseModel) and not issubclass(held, ConfigSection):
                raise TypeError(
                    f"{where} holds {held.__name__}, which is not a ConfigSection; "
                    "unknown keys under it would be dropped"
                )


def _check_schema(root: type[ConfigSection]) -> None:
    """Run `_check_section_fields` on the root and every section under it.

    A section is checked when it is defined, unless a forward reference left
    its field types unknown then. Such a section is resolved and checked here,
    on load. The others are checked a second time, which costs less than
    tracking which ones were skipped."""
    to_visit, seen = [root], set()
    while to_visit:
        section = to_visit.pop()
        if section in seen:
            continue
        seen.add(section)
        if not section.__pydantic_complete__:
            section.model_rebuild()  # resolves the forward reference or raises
        _check_section_fields(section)
        for field in section.model_fields.values():
            for held in _types_in(field.annotation):
                if issubclass(held, ConfigSection):
                    to_visit.append(held)


class BaseConfig(ConfigSection):
    """Base class for the root of a config schema: subclass it and declare the
    fields, then `load` a file or `from_dict` a parsed one."""

    @classmethod
    def load(cls, config_file: str | os.PathLike[str]) -> Self:
        """Build the config from one TOML, YAML or JSON file."""
        return cls.from_dict(read_config_file(config_file))

    @classmethod
    def from_dict(cls, document: Mapping[str, Any]) -> Self:
        """Build the config from an already parsed file, such as one a command
        line applied its overrides to.

        Raises:
            ValidationError: for everything the schema refuses. An unknown key
                is reported with the closest field of its section the
                document does not set already, when one is close.
        """
        _check_schema(cls)
        try:
            return cls.model_validate(document)
        except ValidationError as error:
            suggested = with_key_suggestions(cls, document, error)
            if suggested is None:
                raise
            raise suggested from error

    def to_resolved_dict(self) -> dict[str, Any]:
        """A JSON-compatible dict that loads back to this config, defaults
        filled in."""
        return self.model_dump(mode="json")

    def to_user_dict(self) -> dict[str, Any]:
        """A JSON-compatible dict that loads back to this config, holding only
        the fields that were set and the `kind` of each section that has one."""
        return self.model_dump(mode="json", exclude_unset=True)


def with_key_suggestions(
    root: type[ConfigSection], document: Any, error: ValidationError
) -> ValidationError | None:
    """``error``, raised validating ``document`` as ``root``, with each
    unknown key's message naming the closest field at its place that the
    document does not set already; ``None`` when no key is close to any.

    Every other entry keeps its type, location, input and context. A pickled
    copy loses the suggestion: pydantic rebuilds an ``extra_forbidden`` entry
    with its own message.
    """
    line_errors: list[InitErrorDetails] = []
    suggested = False
    for entry in error.errors():
        closest = []
        if entry["type"] == "extra_forbidden":
            location = entry["loc"]
            closest = difflib.get_close_matches(
                str(location[-1]),
                _unset_field_names_at(root, document, location[:-1]),
                n=1,
            )
        if closest:
            suggested = True
            line_errors.append(
                {
                    "type": PydanticCustomError(
                        "extra_forbidden",
                        "Extra inputs are not permitted; did you mean '{suggestion}'?",
                        {"suggestion": closest[0]},
                    ),
                    "loc": entry["loc"],
                    "input": entry["input"],
                }
            )
        else:
            line_errors.append(_unchanged(entry))
    if not suggested:
        return None
    return ValidationError.from_exception_data(error.title, line_errors)


def _unset_field_names_at(
    root: type[ConfigSection], document: Any, location: tuple[int | str, ...]
) -> list[str]:
    """The field names of the sections an error location points into, less
    the keys the document sets there.

    A location runs through section fields, dictionary keys and list or tuple
    positions. Entering a tagged union, the next part is the tag of the
    variant that was tried, even where a variant has a field of that name.
    """
    reached: list[tuple[Any, bool]] = [(root, False)]
    data = document
    for part in location:
        following: list[tuple[Any, bool]] = []
        entered = False
        for annotation, expects_tag in reached:
            for candidate in _members(annotation):
                if isinstance(candidate, type) and issubclass(candidate, ConfigSection):
                    if expects_tag:
                        if part in _tags(candidate):
                            following.append((candidate, False))
                    elif part in candidate.model_fields:
                        # pydantic moves a field's own Annotated metadata,
                        # the discriminator included, onto its FieldInfo.
                        field = candidate.model_fields[part]
                        following.append(
                            (
                                field.annotation,
                                field.discriminator is not None
                                or _is_tagged_union(field.annotation),
                            )
                        )
                        entered = True
                elif get_origin(candidate) in (dict, Mapping):
                    held = get_args(candidate)[1]
                    following.append((held, _is_tagged_union(held)))
                    entered = True
                elif get_origin(candidate) in (list, tuple) and isinstance(part, int):
                    held = get_args(candidate)[0]
                    following.append((held, _is_tagged_union(held)))
                    entered = True
        # A tag names the variant, not a key of the document.
        if entered:
            data = _child(data, part)
        reached = following
    present = set(data) if isinstance(data, Mapping) else set()
    return sorted(
        {
            name
            for annotation, _ in reached
            for member in _members(annotation)
            if isinstance(member, type) and issubclass(member, ConfigSection)
            for name in member.model_fields
        }
        - present
    )


def _child(data: Any, part: int | str) -> Any:
    """The value at ``part`` of a mapping or a sequence, or ``None``."""
    if isinstance(data, Mapping):
        return data.get(part)
    if isinstance(data, (list, tuple)) and isinstance(part, int) and part < len(data):
        return data[part]
    return None


def _is_tagged_union(annotation: Any) -> bool:
    """Whether ``annotation`` is a union pydantic picks a variant of by tag,
    or such a union or ``None``."""
    alternatives = [annotation]
    if get_origin(annotation) in (Union, UnionType):
        alternatives.extend(get_args(annotation))
    return any(
        get_origin(alternative) is Annotated
        and any(
            getattr(metadata, "discriminator", None) is not None
            for metadata in get_args(alternative)[1:]
        )
        for alternative in alternatives
    )


def _members(annotation: Any) -> Iterator[Any]:
    """The alternatives of an annotation, with ``Annotated`` and unions
    unwrapped."""
    origin = get_origin(annotation)
    if origin is Annotated:
        yield from _members(get_args(annotation)[0])
    elif origin in (Union, UnionType):
        for argument in get_args(annotation):
            yield from _members(argument)
    else:
        yield annotation


def _tags(section: type[ConfigSection]) -> tuple[Any, ...]:
    """The values of a section's ``kind`` literal, the tag pydantic puts in
    an error location inside a tagged union."""
    kind = section.model_fields.get("kind")
    if kind is None or get_origin(kind.annotation) is not Literal:
        return ()
    return get_args(kind.annotation)


#: pydantic's own error types, which it renders from their context.
_BUILT_IN_ERROR_TYPES = frozenset(get_args(ErrorType))


def _unchanged(entry: ErrorDetails) -> InitErrorDetails:
    """An error entry as it was, to rebuild a ValidationError with.

    A built-in entry is rebuilt from its type and context, so it renders,
    pickles and compares as pydantic's own. Any other keeps its type, its
    rendered message and its context.
    """
    error_type = entry["type"]
    if error_type in _BUILT_IN_ERROR_TYPES:
        rebuilt: InitErrorDetails = {
            "type": error_type,
            "loc": entry["loc"],
            "input": entry["input"],
        }
        if "ctx" in entry:
            rebuilt["ctx"] = entry["ctx"]
        return rebuilt
    return {
        "type": PydanticCustomError(
            cast(LiteralString, error_type),
            cast(LiteralString, entry["msg"]),
            entry.get("ctx"),
        ),
        "loc": entry["loc"],
        "input": entry["input"],
    }
