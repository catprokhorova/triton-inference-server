import json
import numpy as np
from sentence_transformers import SentenceTransformer
import torch
import triton_python_backend_utils as pb_utils


class TritonPythonModel:
    def initialize(self, args):
        self.model_config = json.loads(args["model_config"])
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = SentenceTransformer("all-MiniLM-L6-v2", device=device)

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

            raw_arr = text_tensor.as_numpy()
            texts = [
                item.decode("utf-8") if isinstance(item, bytes) else str(item)
                for item in raw_arr.flatten()
            ]

            embeddings = self.model.encode(
                texts, convert_to_numpy=True, show_progress_bar=False
            ).astype(np.float32)

            out_tensor = pb_utils.Tensor("EMBEDDING", embeddings)
            responses.append(pb_utils.InferenceResponse(output_tensors=[out_tensor]))

        return responses

    def finalize(self):
        pass
