"""Analysis-only compatibility amendment; frozen policies and completed runs unchanged."""
import copy
import hashlib
import json
from pathlib import Path
import resume_ap_action_repair_services_20261120 as infrastructure

run = infrastructure.run


def compatible_manifest(manifest):
    result = copy.deepcopy(manifest)
    for state in result['states']:
        for prediction in state['predictions'].values():
            values = prediction['values']
            prediction.setdefault('predicted_advantages', [v - values[0] for v in values])
    return result


def install():
    original_analyze = run.diagnostic.analyze
    original_diagnostics = run.run_diagnostics

    def analyze(manifest):
        return original_analyze(compatible_manifest(manifest))

    def diagnostics():
        # All smoke jobs can be cached on resume. Explicitly restore services
        # before unfinished real continuations; service() checks ownership.
        run.service('Qwen3-14B', 8041)
        run.service('Meta-Llama-3.1-8B-Instruct', 8042)
        return original_diagnostics()

    run.diagnostic.analyze = analyze
    run.run_diagnostics = diagnostics


def main():
    out = run.OUT
    old = json.loads((out / 'status.json').read_text())
    if old.get('stage') == 'needs_attention' and not (out / 'runtime_failure_01.json').exists():
        run.engine.immutable(out / 'runtime_failure_01.json', old)
    sources = {str(Path(__file__).resolve()): hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    amendment = dict(id='runtime_analysis_amendment_r2', sources=sources,
        cause="New manifest lacks predicted_advantages expected by reused analyzer.",
        change="Derive values[i] - values[0] in an in-memory copy only; restart owned model services before resumed diagnostics.",
        frozen_manifest_unchanged=True, policy_selection_unchanged=True,
        completed_episodes_reused=True, no_score_based_reruns=True)
    run.engine.immutable(out / 'runtime_analysis_amendment_r2.json', amendment)
    run.prev.freeze('action_repair_20261120_runtime_r2', sources, amendment)
    install()
    infrastructure.main()


if __name__ == '__main__':
    main()
