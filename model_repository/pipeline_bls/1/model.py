import json
import numpy as np
import triton_python_backend_utils as pb_utils


class TritonPythonModel:
    def initialize(self, args):
        self.model_config = json.loads(args["model_config"])
        self.threshold = 0.5

    def execute(self, requests):
        responses = []

        for request in requests:
            text_tensor = pb_utils.get_input_tensor_by_name(request, "TEXT")
            if text_tensor is None:
                responses.append(
                    pb_utils.InferenceResponse(
                        error=pb_utils.TritonError("Input 'TEXT' tensor not found")
                    )
                )
                continue

            raw_text = text_tensor.as_numpy()

            # 1. Call embedding model
            emb_req = pb_utils.InferenceRequest(
                model_name="embedding",
                requested_output_names=["EMBEDDING"],
                inputs=[text_tensor],
            )
            emb_resp = emb_req.exec()
            if emb_resp.has_error():
                responses.append(
                    pb_utils.InferenceResponse(
                        error=pb_utils.TritonError(
                            f"Embedding step failed: {emb_resp.error().message()}"
                        )
                    )
                )
                continue

            emb_tensor = pb_utils.get_output_tensor_by_name(emb_resp, "EMBEDDING")

            # 2. Call classifier model
            clf_input = pb_utils.Tensor("FLOAT_EMBEDDINGS", emb_tensor.as_numpy())
            clf_req = pb_utils.InferenceRequest(
                model_name="classifier",
                requested_output_names=["PROBABILITIES"],
                inputs=[clf_input],
            )
            clf_resp = clf_req.exec()
            if clf_resp.has_error():
                responses.append(
                    pb_utils.InferenceResponse(
                        error=pb_utils.TritonError(
                            f"Classifier step failed: {clf_resp.error().message()}"
                        )
                    )
                )
                continue

            probs_tensor = pb_utils.get_output_tensor_by_name(clf_resp, "PROBABILITIES")
            probs = probs_tensor.as_numpy()[0]
            question_score = float(probs[1])
            is_question = question_score >= self.threshold

            label = "question" if is_question else "statement"
            score = question_score if is_question else float(probs[0])

            # 3. Conditional execution: call generation if question
            generated_text = ""
            if is_question:
                sampling_params = json.dumps({
                    "temperature": 0.2,
                    "max_tokens": 128,
                })
                gen_inputs = [
                    pb_utils.Tensor("text_input", raw_text),
                    pb_utils.Tensor(
                        "sampling_parameters",
                        np.array([sampling_params], dtype=object),
                    ),
                ]
                gen_req = pb_utils.InferenceRequest(
                    model_name="generation",
                    requested_output_names=["text_output"],
                    inputs=gen_inputs,
                )
                gen_resp = gen_req.exec()

                if gen_resp.has_error():
                    generated_text = f"[Generation skipped or failed: {gen_resp.error().message()}]"
                else:
                    out_t = pb_utils.get_output_tensor_by_name(gen_resp, "text_output")
                    out_arr = out_t.as_numpy()
                    item = out_arr[0]
                    generated_text = item.decode("utf-8") if isinstance(item, bytes) else str(item)
            else:
                generated_text = (
                    "Input is classified as a statement. LLM generation skipped."
                )

            # 4. Build output payload
            summary = {
                "label": label,
                "confidence": round(score, 4),
                "is_question": is_question,
                "generated_text": generated_text,
            }
            summary_json = json.dumps(summary, ensure_ascii=False)

            out_resp = pb_utils.Tensor("RESPONSE", np.array([summary_json], dtype=object))
            out_label = pb_utils.Tensor("LABEL", np.array([label], dtype=object))
            out_score = pb_utils.Tensor("SCORE", np.array([score], dtype=np.float32))

            responses.append(
                pb_utils.InferenceResponse(
                    output_tensors=[out_resp, out_label, out_score]
                )
            )

        return responses

    def finalize(self):
        pass
