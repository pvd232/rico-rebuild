"""Define immutable primitive-source identities shared by biological priors."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, model_validator
from viper.http import EnvSecretRef

from rico.files import write_bytes_atomic
from rico.serialization import canonical_model_json_bytes


class SourceModel(BaseModel):
    """Reject unknown fields in retained primitive-source records."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class ParserInput(SourceModel):
    """Name the parser and frozen settings that consume one primitive source."""

    implementation: str = Field(
        min_length=1,
        description="Repository symbol that parses the acquired source bytes.",
    )
    parameters: dict[str, object] = Field(
        default_factory=dict,
        description="JSON-compatible parser settings fixed for this source version.",
    )


class TypedOutput(SourceModel):
    """Name one typed dataset produced by parsing a primitive source."""

    role: str = Field(
        min_length=1,
        description="Stable biological role of the parsed output.",
    )
    media_type: str = Field(
        min_length=1,
        description="Media type expected from the parser output.",
    )


class SourceRequest(SourceModel):
    """Retain the exact operation used to acquire one source file."""

    method: Literal["GET", "POST", "collection", "restore"]
    url: HttpUrl | None = Field(
        default=None,
        description="Original provider URL for a network acquisition.",
    )
    headers: dict[str, str] = Field(
        default_factory=dict,
        description="Non-secret request headers required by the provider.",
    )
    credentials: EnvSecretRef | None = Field(
        default=None,
        description="Environment credential authorized for the raw source's HTTP origin.",
    )
    redirect_hosts: tuple[str, ...] = Field(
        default=(),
        description="Additional reviewed hosts allowed to serve redirected bytes.",
    )
    form: dict[str, str] = Field(
        default_factory=dict,
        description="Form fields required by an original-source POST request.",
    )
    parameters: dict[str, object] = Field(
        default_factory=dict,
        description="Reviewed query recipe for a deterministic multi-request collection.",
    )
    restore_uri: str | None = Field(
        default=None,
        description="Immutable artifact URI used when the provider cannot replay old bytes.",
    )

    @model_validator(mode="after")
    def validate_route(self) -> Self:
        """Require one network URL or one immutable restore URI, never both."""
        if self.method == "restore":
            if self.restore_uri is None or self.url is not None:
                raise ValueError("restore requests require only restore_uri")
        elif self.url is None or self.restore_uri is not None:
            raise ValueError("network requests require only url")
        if self.method != "POST" and self.form:
            raise ValueError("only POST requests may contain form fields")
        if self.method != "collection" and self.parameters:
            raise ValueError("only collection requests may contain parameters")
        if self.credentials is not None and self.method != "GET":
            raise ValueError("source credentials require a native GET download")
        return self


class PrimitiveSourceFile(SourceModel):
    """Identify one exact raw file supplied by a primitive biological source."""

    file_id: str = Field(
        min_length=1,
        pattern=r"^[a-z0-9][a-z0-9_]*$",
        description="Stable file name used by VIPER stage inputs and outputs.",
    )
    filename: str = Field(
        min_length=1,
        description="Filename preserved inside the source artifact.",
    )
    media_type: str = Field(
        min_length=1,
        description="Media type of the acquired bytes before parsing.",
    )
    sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description="Required SHA-256 digest of the complete source body.",
    )
    bytes: int = Field(
        gt=0,
        description="Required byte count of the complete source body.",
    )
    origin_url: HttpUrl | None = Field(
        default=None,
        description="Original publisher URL when acquisition uses an immutable mirror.",
    )
    acquisition_note: str | None = Field(
        default=None,
        description="Reason the executable acquisition route differs from the origin URL.",
    )
    request: SourceRequest


class PrimitiveSource(SourceModel):
    """Group files acquired once and reused by every derived prior consumer."""

    source_id: str = Field(
        min_length=1,
        pattern=r"^[a-z0-9][a-z0-9_]*$",
        description="Stable identity of the primitive biological source.",
    )
    provider: str = Field(
        min_length=1,
        description="Organization that publishes the source data.",
    )
    version: str = Field(
        min_length=1,
        description="Provider release, accession, or reviewed acquisition identity.",
    )
    consumers: tuple[str, ...] = Field(
        min_length=1,
        description="Derived prior families that read this source artifact.",
    )
    files: tuple[PrimitiveSourceFile, ...] = Field(
        min_length=1,
        description="Exact raw files that constitute this source version.",
    )
    parser: ParserInput
    typed_outputs: tuple[TypedOutput, ...] = Field(
        min_length=1,
        description="Typed datasets that the declared parser must produce.",
    )

    @model_validator(mode="after")
    def validate_files(self) -> Self:
        """Reject duplicate file identities and destination names."""
        file_ids = tuple(item.file_id for item in self.files)
        filenames = tuple(item.filename for item in self.files)
        if len(file_ids) != len(set(file_ids)):
            raise ValueError(f"source {self.source_id} repeats a file_id")
        if len(filenames) != len(set(filenames)):
            raise ValueError(f"source {self.source_id} repeats a filename")
        return self


class PriorSourceCatalog(SourceModel):
    """Retain the ordered primitive sources needed by one reconstruction boundary."""

    schema_version: Literal[1] = 1
    scope: Literal["model_priors"] = Field(
        description="HGNC, interaction, complex and curated regulation sources used by the final models."
    )
    sources: tuple[PrimitiveSource, ...] = Field(
        min_length=1,
        description="Primitive sources in deterministic execution order.",
    )

    @model_validator(mode="after")
    def validate_sources(self) -> Self:
        """Reject duplicate source identities before declarations can overwrite them."""
        source_ids = tuple(source.source_id for source in self.sources)
        if len(source_ids) != len(set(source_ids)):
            raise ValueError("source catalog repeats a source_id")
        return self


def load_prior_source_catalog(path: Path) -> PriorSourceCatalog:
    """Load and validate one machine-readable primitive-source catalog."""
    return PriorSourceCatalog.model_validate_json(path.read_text(encoding="utf-8"))


def write_prior_source_catalog(path: Path, catalog: PriorSourceCatalog) -> None:
    """Atomically write the canonical JSON encoding of a validated catalog."""
    write_bytes_atomic(path, canonical_model_json_bytes(catalog))
