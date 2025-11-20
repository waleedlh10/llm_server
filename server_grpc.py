from concurrent import futures
import pprint
import grpc
import json
import llm_service_pb2
import llm_service_pb2_grpc
from ollama import chat  # ton SDK Ollama

def res_to_json(res):
    return {
        "model": getattr(res, "model", None),
        "created_at": getattr(res, "created_at", None),
        "done": getattr(res, "done", None),
        "done_reason": getattr(res, "done_reason", None),
        "total_duration": getattr(res, "total_duration", None),
        "load_duration": getattr(res, "load_duration", None),
        "prompt_eval_count": getattr(res, "prompt_eval_count", None),
        "prompt_eval_duration": getattr(res, "prompt_eval_duration", None),
        "eval_count": getattr(res, "eval_count", None),
        "eval_duration": getattr(res, "eval_duration", None),
        "logprobs": getattr(res, "logprobs", None),
        "message": {
            "role": getattr(res.message, "role", None),
            "content": getattr(res.message, "content", None),
            "thinking": getattr(res.message, "thinking", None),
            "images": getattr(res.message, "images", None),
            "tool_name": getattr(res.message, "tool_name", None),
            "tool_calls": getattr(res.message, "tool_calls", None),
        }
    }

class LLMServiceServicer(llm_service_pb2_grpc.LLMServiceServicer):
    def Generate(self, request, context):
        prompt = request.prompt

        # Appel à Ollama
        res = chat(
            model="qwen2.5:1.5b",
            messages=[{"role": "user", "content": prompt}]
        )

        # Convert res to JSON string
        json_response = json.dumps(res_to_json(res=res), ensure_ascii=False, indent=2)
        pprint.pprint(json_response)

        # Return as string because gRPC Response expects a string
        return llm_service_pb2.Response(result=json_response)

def serve():
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=10))
    llm_service_pb2_grpc.add_LLMServiceServicer_to_server(LLMServiceServicer(), server)
    
    # Pour accepter les connexions locales
    server.add_insecure_port('[::]:50051')
    server.start()
    print("🚀 gRPC LLM server running on port 50051")
    server.wait_for_termination()

if __name__ == "__main__":
    serve()
