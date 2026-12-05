"""Explicit, versioned catalog of supported analyses."""

from __future__ import annotations

from uncertaintycat_core.contracts import AnalysisCatalogEntry
from uncertaintycat_core.errors import UnknownAnalysisError
from uncertaintycat_core.plugins.ancova import plugin as ancova_plugin
from uncertaintycat_core.plugins.base import AnalysisPlugin
from uncertaintycat_core.plugins.calibration_nlls import plugin as calibration_nlls_plugin
from uncertaintycat_core.plugins.convergence import plugin as convergence_plugin
from uncertaintycat_core.plugins.correlation import plugin as correlation_plugin
from uncertaintycat_core.plugins.eda import plugin as eda_plugin
from uncertaintycat_core.plugins.fast import plugin as fast_plugin
from uncertaintycat_core.plugins.gpr import plugin as gpr_plugin
from uncertaintycat_core.plugins.hsic import plugin as hsic_plugin
from uncertaintycat_core.plugins.monte_carlo import plugin as monte_carlo_plugin
from uncertaintycat_core.plugins.morris import plugin as morris_plugin
from uncertaintycat_core.plugins.pce import plugin as pce_plugin
from uncertaintycat_core.plugins.quantile_confidence import plugin as quantile_confidence_plugin
from uncertaintycat_core.plugins.rank_sobol import plugin as rank_sobol_plugin
from uncertaintycat_core.plugins.reliability import plugin as reliability_plugin
from uncertaintycat_core.plugins.sobol import plugin as sobol_plugin
from uncertaintycat_core.plugins.space_filling_design import plugin as space_filling_design_plugin
from uncertaintycat_core.plugins.target_hsic import plugin as target_hsic_plugin
from uncertaintycat_core.plugins.taylor import plugin as taylor_plugin

_PLUGINS: dict[str, AnalysisPlugin] = {
    plugin.key: plugin
    for plugin in (
        monte_carlo_plugin,
        quantile_confidence_plugin,
        eda_plugin,
        correlation_plugin,
        ancova_plugin,
        sobol_plugin,
        rank_sobol_plugin,
        fast_plugin,
        hsic_plugin,
        target_hsic_plugin,
        taylor_plugin,
        morris_plugin,
        convergence_plugin,
        space_filling_design_plugin,
        reliability_plugin,
        pce_plugin,
        gpr_plugin,
        calibration_nlls_plugin,
    )
}


def get_plugin(key: str) -> AnalysisPlugin:
    try:
        return _PLUGINS[key]
    except KeyError as exc:
        raise UnknownAnalysisError(f"Unknown analysis key: {key}") from exc


def analysis_catalog() -> list[AnalysisCatalogEntry]:
    return [plugin.catalog_entry() for plugin in _PLUGINS.values()]
