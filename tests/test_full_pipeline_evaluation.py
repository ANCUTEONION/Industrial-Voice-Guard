from industrial_asr.pipeline.four_stage import PipelineResult
from scripts.remote_transcribe_server import _pipeline_result_to_response


def test_remote_response_contains_evidence_and_validator_metadata():
    result = PipelineResult(
        audio_path="a.wav",
        asr_text="功料学底板",
        asr_backend="sensevoice-small",
        punc_text="功料学底板",
        rule_text="供料靴底板",
        final_text="供料靴底板",
        evidence={"matches": [{"canonical": "供料靴底板"}]},
        validator={"accepted": True, "reason": "accepted"},
    )

    response = _pipeline_result_to_response(result)

    assert response["evidence"]["matches"][0]["canonical"] == "供料靴底板"
    assert response["validator"]["accepted"] is True
