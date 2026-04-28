#
# Typed local experiment controls for this EOGS submodule.
#
# These knobs intentionally live inside thirdparty/EOGS so the root SatSplat
# repository can keep EOGS as a separate research component.
#

from __future__ import annotations

import dataclasses
import json
import os
from dataclasses import dataclass, field, replace
from enum import Enum
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence


class ConfigError(ValueError):
    """Raised when an EOGS experiment config is malformed."""


class _StringEnum(str, Enum):
    @classmethod
    def parse(cls, value: Any, field_name: str):
        if isinstance(value, cls):
            return value
        if value is None:
            raise ConfigError(f"{field_name} cannot be null")
        normalized = str(value).strip().lower().replace("-", "_")
        for item in cls:
            if normalized in {item.value, item.name.lower()}:
                return item
        allowed = ", ".join(item.value for item in cls)
        raise ConfigError(f"Unsupported {field_name}={value!r}; expected one of: {allowed}")


class RenderBackend(_StringEnum):
    DIFF_GAUSSIAN = "diff_gaussian"
    GSPLAT = "gsplat"


class CameraSemanticMode(_StringEnum):
    VENDORED = "vendored"
    CHART = "chart"
    REPROJECTION = "reprojection"
    INVERT_Z = "invert_z"


class ShadowSemantics(_StringEnum):
    VENDORED = "vendored"
    ROUNDTRIP_GUARD = "roundtrip_guard"
    INVERTZ_BASIS_ONLY = "invertz_basis_only"
    SATSPLAT_INVERT_Z = "satsplat_invert_z"


@dataclass(frozen=True)
class RenderConfig:
    backend: RenderBackend = RenderBackend.DIFF_GAUSSIAN
    gsplat_path: Optional[str] = None
    collect_projection_diagnostics: bool = False

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> "RenderConfig":
        return cls(
            backend=RenderBackend.parse(raw.get("backend", RenderBackend.DIFF_GAUSSIAN), "render.backend"),
            gsplat_path=_optional_str(raw.get("gsplat_path")),
            collect_projection_diagnostics=_parse_bool(
                raw.get("collect_projection_diagnostics", False),
                "render.collect_projection_diagnostics",
            ),
        )


@dataclass(frozen=True)
class CameraSemanticsConfig:
    mode: CameraSemanticMode = CameraSemanticMode.VENDORED
    shadow: ShadowSemantics = ShadowSemantics.VENDORED
    swaps: tuple[str, ...] = ()

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> "CameraSemanticsConfig":
        return cls(
            mode=CameraSemanticMode.parse(raw.get("mode", CameraSemanticMode.VENDORED), "camera.mode"),
            shadow=ShadowSemantics.parse(raw.get("shadow", ShadowSemantics.VENDORED), "camera.shadow"),
            swaps=_parse_str_tuple(raw.get("swaps", ()), "camera.swaps"),
        )


@dataclass(frozen=True)
class DiagnosticsConfig:
    enabled: bool = False
    output_dir: str = "experiment_diagnostics"
    steps: tuple[int, ...] = ()
    loss_schedule: bool = True
    render: bool = False
    prune_boundary: bool = False
    support_trace: bool = False
    tensor_topk: int = 2048
    threshold_band: float = 0.05

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> "DiagnosticsConfig":
        return cls(
            enabled=_parse_bool(raw.get("enabled", False), "diagnostics.enabled"),
            output_dir=str(raw.get("output_dir", "experiment_diagnostics")).strip() or "experiment_diagnostics",
            steps=_parse_int_tuple(raw.get("steps", ()), "diagnostics.steps"),
            loss_schedule=_parse_bool(raw.get("loss_schedule", True), "diagnostics.loss_schedule"),
            render=_parse_bool(raw.get("render", False), "diagnostics.render"),
            prune_boundary=_parse_bool(raw.get("prune_boundary", False), "diagnostics.prune_boundary"),
            support_trace=_parse_bool(raw.get("support_trace", False), "diagnostics.support_trace"),
            tensor_topk=_parse_int(raw.get("tensor_topk", 2048), "diagnostics.tensor_topk"),
            threshold_band=_parse_float(raw.get("threshold_band", 0.05), "diagnostics.threshold_band"),
        )

    def should_record(self, iteration: int) -> bool:
        return self.enabled and (not self.steps or int(iteration) in self.steps)


@dataclass(frozen=True)
class PruningConfig:
    enabled: bool = True
    logit_threshold: float = -6.0
    start_iteration: int = 1
    stop_after_iteration: Optional[int] = None

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> "PruningConfig":
        return cls(
            enabled=_parse_bool(raw.get("enabled", True), "pruning.enabled"),
            logit_threshold=_parse_float(raw.get("logit_threshold", -6.0), "pruning.logit_threshold"),
            start_iteration=_parse_int(raw.get("start_iteration", 1), "pruning.start_iteration"),
            stop_after_iteration=_parse_optional_int(
                raw.get("stop_after_iteration"),
                "pruning.stop_after_iteration",
            ),
        )

    def active_at(self, iteration: int) -> bool:
        if not self.enabled or int(iteration) < self.start_iteration:
            return False
        return self.stop_after_iteration is None or int(iteration) <= self.stop_after_iteration


@dataclass(frozen=True)
class LossTermConfig:
    name: str
    start_iteration: int
    weight: float
    enabled: bool = True

    @classmethod
    def from_mapping(cls, name: str, raw: Mapping[str, Any]) -> "LossTermConfig":
        term_name = _normalize_loss_name(str(raw.get("name", name)).strip())
        return cls(
            name=term_name,
            start_iteration=_parse_int(raw.get("start_iteration", raw.get("start", 0)), f"loss_schedule.{name}.start_iteration"),
            weight=_parse_float(raw.get("weight", 0.0), f"loss_schedule.{name}.weight"),
            enabled=_parse_bool(raw.get("enabled", True), f"loss_schedule.{name}.enabled"),
        )

    def active_at(self, iteration: int) -> bool:
        return self.enabled and int(iteration) > self.start_iteration and self.weight != 0.0


_LOSS_PARAM_MAP = {
    "opacity": ("iterstart_L_opacity", "w_L_opacity"),
    "sun_altitude_resample": ("iterstart_L_sun_resample", "w_L_sun_altitude_resample"),
    "sun_rgb_resample": ("iterstart_L_sun_resample", "w_L_sun_rgb_resample"),
    "new_altitude_resample": ("iterstart_L_new_resample", "w_L_new_altitude_resample"),
    "new_rgb_resample": ("iterstart_L_new_resample", "w_L_new_rgb_resample"),
    "TV_altitude": ("iterstart_L_TV_altitude", "w_L_TV_altitude"),
    "erank": ("iterstart_L_erank", "w_L_erank"),
    "nll": ("iterstart_L_nll", "w_L_nll"),
    "translucent_shadows": ("iterstart_shadowmapping", "w_L_translucentshadows"),
    "accumulated_opacity": ("iterstart_L_accumulated_opacity", "w_L_accumulated_opacity"),
}

_LOSS_NAME_ALIASES = {
    "tv_altitude": "TV_altitude",
    "l_tv_altitude": "TV_altitude",
    "translucentshadows": "translucent_shadows",
    "translucent_shadows": "translucent_shadows",
}


@dataclass(frozen=True)
class LossScheduleConfig:
    terms: tuple[LossTermConfig, ...] = ()
    source: str = "optimization_params"

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> "LossScheduleConfig":
        if "terms" in raw:
            terms = tuple(
                LossTermConfig.from_mapping(str(i), term)
                for i, term in enumerate(_expect_sequence(raw["terms"], "loss_schedule.terms"))
            )
        else:
            terms = tuple(
                LossTermConfig.from_mapping(str(name), term)
                for name, term in raw.items()
                if isinstance(term, Mapping)
            )
        return cls(terms=terms, source=str(raw.get("source", "config")))

    @classmethod
    def from_optimization_params(cls, opt: Any) -> "LossScheduleConfig":
        terms = []
        for name, (start_attr, weight_attr) in _LOSS_PARAM_MAP.items():
            if not hasattr(opt, start_attr) or not hasattr(opt, weight_attr):
                continue
            terms.append(
                LossTermConfig(
                    name=name,
                    start_iteration=int(getattr(opt, start_attr)),
                    weight=float(getattr(opt, weight_attr)),
                    enabled=True,
                )
            )
        return cls(terms=tuple(terms), source="optimization_params")

    def has_overrides(self) -> bool:
        return bool(self.terms) and self.source != "optimization_params"

    def apply_to_optimization_params(self, opt: Any) -> None:
        for term in self.terms:
            if term.name not in _LOSS_PARAM_MAP:
                raise ConfigError(f"Unknown loss term {term.name!r}")
            start_attr, weight_attr = _LOSS_PARAM_MAP[term.name]
            setattr(opt, start_attr, int(term.start_iteration))
            setattr(opt, weight_attr, float(term.weight if term.enabled else 0.0))

    def active_terms(self, iteration: int) -> tuple[LossTermConfig, ...]:
        return tuple(term for term in self.terms if term.active_at(iteration))


@dataclass(frozen=True)
class ExperimentConfig:
    render: RenderConfig = field(default_factory=RenderConfig)
    camera: CameraSemanticsConfig = field(default_factory=CameraSemanticsConfig)
    diagnostics: DiagnosticsConfig = field(default_factory=DiagnosticsConfig)
    pruning: PruningConfig = field(default_factory=PruningConfig)
    loss_schedule: LossScheduleConfig = field(default_factory=LossScheduleConfig)

    @classmethod
    def from_sources(cls, config_path: Optional[str] = None, environ: Optional[Mapping[str, str]] = None) -> "ExperimentConfig":
        environ = os.environ if environ is None else environ
        config = cls()

        env_config_path = environ.get("EOGS_EXPERIMENT_CONFIG", "").strip()
        if env_config_path:
            config = config.merge_mapping(_read_json_file(env_config_path))
        if config_path:
            config = config.merge_mapping(_read_json_file(config_path))
        return config.with_env_overrides(environ)

    @classmethod
    def from_env(cls) -> "ExperimentConfig":
        return cls.from_sources()

    def merge_mapping(self, raw: Mapping[str, Any]) -> "ExperimentConfig":
        render = self.render
        camera = self.camera
        diagnostics = self.diagnostics
        pruning = self.pruning
        loss_schedule = self.loss_schedule

        if "render" in raw:
            render = RenderConfig.from_mapping(_expect_mapping(raw["render"], "render"))
        if "camera" in raw:
            camera = CameraSemanticsConfig.from_mapping(_expect_mapping(raw["camera"], "camera"))
        if "diagnostics" in raw:
            diagnostics = DiagnosticsConfig.from_mapping(_expect_mapping(raw["diagnostics"], "diagnostics"))
        if "pruning" in raw:
            pruning = PruningConfig.from_mapping(_expect_mapping(raw["pruning"], "pruning"))
        if "loss_schedule" in raw:
            loss_schedule = LossScheduleConfig.from_mapping(_expect_mapping(raw["loss_schedule"], "loss_schedule"))

        return replace(self, render=render, camera=camera, diagnostics=diagnostics, pruning=pruning, loss_schedule=loss_schedule)

    def with_env_overrides(self, environ: Mapping[str, str]) -> "ExperimentConfig":
        render = self.render
        camera = self.camera
        diagnostics = self.diagnostics
        pruning = self.pruning

        if environ.get("EOGS_RENDER_BACKEND"):
            render = replace(render, backend=RenderBackend.parse(environ["EOGS_RENDER_BACKEND"], "EOGS_RENDER_BACKEND"))
        if environ.get("EOGS_GSPLAT_PATH"):
            render = replace(render, gsplat_path=environ["EOGS_GSPLAT_PATH"].strip())
        if environ.get("EOGS_GSPLAT_PROJECTION_DIAGNOSTICS"):
            render = replace(
                render,
                collect_projection_diagnostics=_parse_bool(
                    environ["EOGS_GSPLAT_PROJECTION_DIAGNOSTICS"],
                    "EOGS_GSPLAT_PROJECTION_DIAGNOSTICS",
                ),
            )

        if environ.get("EOGS_CAMERA_SEMANTICS"):
            camera = replace(camera, mode=CameraSemanticMode.parse(environ["EOGS_CAMERA_SEMANTICS"], "EOGS_CAMERA_SEMANTICS"))
        if environ.get("EOGS_CAMERA_SEMANTIC_SWAPS"):
            camera = replace(camera, swaps=_parse_str_tuple(environ["EOGS_CAMERA_SEMANTIC_SWAPS"], "EOGS_CAMERA_SEMANTIC_SWAPS"))
        if environ.get("EOGS_SHADOW_SEMANTICS"):
            camera = replace(camera, shadow=ShadowSemantics.parse(environ["EOGS_SHADOW_SEMANTICS"], "EOGS_SHADOW_SEMANTICS"))

        diag_enabled = diagnostics.enabled
        if environ.get("EOGS_DIAGNOSTICS"):
            diag_enabled = _parse_bool(environ["EOGS_DIAGNOSTICS"], "EOGS_DIAGNOSTICS")
        if environ.get("EOGS_DIAGNOSTIC_STEPS"):
            diagnostics = replace(diagnostics, steps=_parse_int_tuple(environ["EOGS_DIAGNOSTIC_STEPS"], "EOGS_DIAGNOSTIC_STEPS"))
            diag_enabled = True
        if environ.get("EOGS_DIAGNOSTICS_DIR"):
            diagnostics = replace(diagnostics, output_dir=environ["EOGS_DIAGNOSTICS_DIR"].strip() or diagnostics.output_dir)
        if environ.get("EOGS_LOSS_SCHEDULE_DIAGNOSTICS") or environ.get("EOGS_LOSS_DIAG"):
            diagnostics = replace(
                diagnostics,
                loss_schedule=_parse_bool(
                    environ.get("EOGS_LOSS_SCHEDULE_DIAGNOSTICS", environ.get("EOGS_LOSS_DIAG")),
                    "EOGS_LOSS_SCHEDULE_DIAGNOSTICS",
                ),
            )
            diag_enabled = True
        if environ.get("EOGS_RENDER_DIAGNOSTICS") or environ.get("EOGS_RENDER_DIAG"):
            diagnostics = replace(
                diagnostics,
                render=_parse_bool(
                    environ.get("EOGS_RENDER_DIAGNOSTICS", environ.get("EOGS_RENDER_DIAG")),
                    "EOGS_RENDER_DIAGNOSTICS",
                ),
            )
            diag_enabled = True
        if environ.get("EOGS_PRUNE_DIAGNOSTICS") or environ.get("EOGS_PRUNE_BOUNDARY_DIAG"):
            diagnostics = replace(
                diagnostics,
                prune_boundary=_parse_bool(
                    environ.get("EOGS_PRUNE_DIAGNOSTICS", environ.get("EOGS_PRUNE_BOUNDARY_DIAG")),
                    "EOGS_PRUNE_DIAGNOSTICS",
                ),
            )
            diag_enabled = True
        if environ.get("EOGS_SUPPORT_TRACE") or environ.get("EOGS_SUPPORT_TRACE_DIAG"):
            diagnostics = replace(
                diagnostics,
                support_trace=_parse_bool(
                    environ.get("EOGS_SUPPORT_TRACE", environ.get("EOGS_SUPPORT_TRACE_DIAG")),
                    "EOGS_SUPPORT_TRACE",
                ),
            )
            diag_enabled = True
        if environ.get("EOGS_PRUNE_BOUNDARY_TOPK"):
            diagnostics = replace(
                diagnostics,
                tensor_topk=_parse_int(environ["EOGS_PRUNE_BOUNDARY_TOPK"], "EOGS_PRUNE_BOUNDARY_TOPK"),
            )
        if environ.get("EOGS_PRUNE_BOUNDARY_BAND"):
            diagnostics = replace(
                diagnostics,
                threshold_band=_parse_float(environ["EOGS_PRUNE_BOUNDARY_BAND"], "EOGS_PRUNE_BOUNDARY_BAND"),
            )
        legacy_step_vars = (
            "EOGS_LOSS_DIAG_STEPS",
            "EOGS_RENDER_DIAG_STEPS",
            "EOGS_PRUNE_BOUNDARY_DIAG_STEPS",
            "EOGS_SUPPORT_TRACE_DIAG_STEPS",
        )
        if environ.get("EOGS_LOSS_DIAG_STEPS"):
            diagnostics = replace(diagnostics, loss_schedule=True)
        if environ.get("EOGS_RENDER_DIAG_STEPS"):
            diagnostics = replace(diagnostics, render=True)
        if environ.get("EOGS_PRUNE_BOUNDARY_DIAG_STEPS"):
            diagnostics = replace(diagnostics, prune_boundary=True)
        if environ.get("EOGS_SUPPORT_TRACE_DIAG_STEPS"):
            diagnostics = replace(diagnostics, support_trace=True)
        legacy_steps = _merge_env_steps(environ, legacy_step_vars)
        if legacy_steps:
            diagnostics = replace(diagnostics, steps=tuple(sorted(set(diagnostics.steps) | set(legacy_steps))))
            diag_enabled = True
        diagnostics = replace(diagnostics, enabled=diag_enabled)

        if environ.get("EOGS_DISABLE_PRUNE"):
            pruning = replace(
                pruning,
                enabled=not _parse_bool(environ["EOGS_DISABLE_PRUNE"], "EOGS_DISABLE_PRUNE"),
            )
        if environ.get("EOGS_PRUNE_LOGIT_THRESHOLD"):
            pruning = replace(
                pruning,
                logit_threshold=_parse_float(environ["EOGS_PRUNE_LOGIT_THRESHOLD"], "EOGS_PRUNE_LOGIT_THRESHOLD"),
            )
        if environ.get("EOGS_PRUNE_START_ITER"):
            pruning = replace(
                pruning,
                start_iteration=_parse_int(environ["EOGS_PRUNE_START_ITER"], "EOGS_PRUNE_START_ITER"),
            )
        if environ.get("EOGS_PRUNE_STOP_AFTER_ITER"):
            pruning = replace(
                pruning,
                stop_after_iteration=_parse_int(environ["EOGS_PRUNE_STOP_AFTER_ITER"], "EOGS_PRUNE_STOP_AFTER_ITER"),
            )

        return replace(self, render=render, camera=camera, diagnostics=diagnostics, pruning=pruning)

    def with_loss_schedule_from(self, opt: Any) -> "ExperimentConfig":
        source = "config+optimization_params" if self.loss_schedule.has_overrides() else "optimization_params"
        schedule = replace(LossScheduleConfig.from_optimization_params(opt), source=source)
        return replace(self, loss_schedule=schedule)

    def apply_loss_schedule_overrides(self, opt: Any) -> None:
        if self.loss_schedule.has_overrides():
            self.loss_schedule.apply_to_optimization_params(opt)

    def to_dict(self) -> dict[str, Any]:
        return _to_jsonable(self)

    def write_json(self, path: str | Path) -> None:
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _read_json_file(path: str | Path) -> Mapping[str, Any]:
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return _expect_mapping(data, str(config_path))


def _to_jsonable(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if dataclasses.is_dataclass(value):
        return {field.name: _to_jsonable(getattr(value, field.name)) for field in dataclasses.fields(value)}
    if isinstance(value, Mapping):
        return {str(key): _to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_to_jsonable(item) for item in value]
    return value


def _expect_mapping(value: Any, field_name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ConfigError(f"{field_name} must be an object")
    return value


def _expect_sequence(value: Any, field_name: str) -> Sequence[Any]:
    if isinstance(value, str) or not isinstance(value, Sequence):
        raise ConfigError(f"{field_name} must be a list")
    return value


def _optional_str(value: Any) -> Optional[str]:
    if value is None:
        return None
    stripped = str(value).strip()
    return stripped or None


def _parse_bool(value: Any, field_name: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in {0, 1}:
        return bool(value)
    normalized = str(value).strip().lower()
    if normalized in {"1", "true", "yes", "y", "on"}:
        return True
    if normalized in {"0", "false", "no", "n", "off", ""}:
        return False
    raise ConfigError(f"{field_name} must be a boolean")


def _parse_int(value: Any, field_name: str) -> int:
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{field_name} must be an integer") from exc


def _parse_optional_int(value: Any, field_name: str) -> Optional[int]:
    if value is None or value == "":
        return None
    return _parse_int(value, field_name)


def _parse_float(value: Any, field_name: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{field_name} must be a number") from exc


def _parse_str_tuple(value: Any, field_name: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        parts = value.replace(";", ",").split(",")
    else:
        parts = _expect_sequence(value, field_name)
    return tuple(str(part).strip() for part in parts if str(part).strip())


def _parse_int_tuple(value: Any, field_name: str) -> tuple[int, ...]:
    if value is None or value == "":
        return ()
    if isinstance(value, str):
        parts = value.replace(";", ",").split(",")
    else:
        parts = _expect_sequence(value, field_name)
    return tuple(sorted({_parse_int(part, field_name) for part in parts if str(part).strip()}))


def _normalize_loss_name(name: str) -> str:
    normalized = name.strip()
    alias_key = normalized.replace("-", "_").lower()
    return _LOSS_NAME_ALIASES.get(alias_key, normalized)


def _merge_env_steps(environ: Mapping[str, str], names: Sequence[str]) -> tuple[int, ...]:
    merged: set[int] = set()
    for name in names:
        raw = environ.get(name, "").strip()
        if raw:
            merged.update(_parse_int_tuple(raw, name))
    return tuple(sorted(merged))
