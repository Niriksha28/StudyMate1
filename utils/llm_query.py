import os
from typing import Optional, Tuple, Optional as Opt
import time
import json
from typing import Any

def _build_prompt(question: str, context: str) -> str:
    system = (
        "You are StudyMate, a helpful academic assistant. Answer the user's question "
        "using ONLY the provided context. If the answer is not in the context, say you don't know. "
        "Cite sources inline in square brackets using the pattern [source: FILENAME p. PAGE]."
    )
    instruction = (
        f"Context:\n{context}\n\n"
        f"Question: {question}\n\n"
        "Answer (be concise and cite sources):"
    )
    return f"{system}\n\n{instruction}"

_LOCAL_PIPELINE_CACHE = {}

def _shrink_text(text: str, max_chars: int = 3000) -> str:
    if len(text) <= max_chars:
        return text
    half = max_chars // 2
    return text[:half] + "\n...\n" + text[-half:]

def _get_local_pipeline(model_name: str):
    global _LOCAL_PIPELINE_CACHE
    if model_name in _LOCAL_PIPELINE_CACHE:
        return _LOCAL_PIPELINE_CACHE[model_name]
    try:
        from transformers import pipeline
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(
            "The 'transformers' package is required for local mode. Install it and restart the app."
        ) from exc
    # Force CPU to avoid accidental Accelerate 'disk' offload device on Windows
    pipe = pipeline(
        task="text2text-generation",
        model=model_name,
        device=-1,  # CPU
        model_kwargs={"torch_dtype": "float32"},
    )
    _LOCAL_PIPELINE_CACHE[model_name] = pipe
    return pipe

def _try_watsonx() -> Tuple[bool, Optional[object], dict]:
    api_key = os.getenv("WATSONX_API_KEY")
    url = os.getenv("WATSONX_URL")
    project_id: Optional[str] = os.getenv("WATSONX_PROJECT_ID")
    space_id: Optional[str] = os.getenv("WATSONX_SPACE_ID")
    if not api_key or not url or (not project_id and not space_id):
        return False, None, {}
    try:
        from ibm_watsonx_ai import Credentials
        from ibm_watsonx_ai.foundation_models import Model
        credentials = Credentials(url=url, api_key=api_key)
        target_kwargs = {"project_id": project_id} if project_id else {"space_id": space_id}
        return True, (Model, credentials, target_kwargs), {}
    except Exception:
        return False, None, {}

def generate_answer(
    question: str,
    context: str,
    backend: str = "auto",  # 'auto' | 'watsonx' | 'local' | 'hf'
    model_id: str = "mistralai/mixtral-8x7b-instruct-v01",
    local_model: str = "google/flan-t5-base",
    hf_model: str = "ibm-granite/granite-8b-instruct",
    hf_token: Opt[str] = None,
    max_new_tokens: int = 512,
    temperature: float = 0.2,
) -> str:
    """Generate an answer using IBM Watsonx (if available) or a local CPU model.

    Local backend uses a Transformers text2text pipeline (default: FLAN-T5-base).
    """
    prompt = _build_prompt(question=question, context=_shrink_text(context))

    use_watsonx = False
    use_hf = False
    if backend == "watsonx":
        use_watsonx = True
    elif backend == "hf":
        use_hf = True
    elif backend == "auto":
        ok, payload, _ = _try_watsonx()
        use_watsonx = ok
    else:
        use_watsonx = False

    if use_watsonx:
        ok, payload, _ = _try_watsonx()
        if not ok or payload is None:
            # fallback to local
            use_watsonx = False
        else:
            Model, credentials, target_kwargs = payload  # type: ignore[misc]
            params = {
                "decoding_method": "greedy",
                "max_new_tokens": max_new_tokens,
                "temperature": temperature,
                "repetition_penalty": 1.05,
            }
            model = Model(model_id=model_id, credentials=credentials, **target_kwargs)
            result = model.generate_text(prompt=prompt, params=params)
            if isinstance(result, str):
                return result.strip()
            try:
                return (result.get("results", [{}])[0].get("generated_text", "")).strip()
            except Exception:
                return str(result)

    if use_hf:
        # THIS IS WHERE THE ENVIRONMENT VARIABLE IS READ
        token = (
            (hf_token.strip() if hf_token else None)
            or os.getenv("HUGGINGFACE_API_TOKEN")  # <-- Environment variable option
            or os.getenv("HF_API_TOKEN")           # <-- Alternative env variable
        )
        if not token:
            raise RuntimeError("Missing Hugging Face API token. Set HUGGINGFACE_API_TOKEN or provide one in the UI.")
        hf_model = (hf_model or "ibm-granite/granite-8b-instruct").strip()
        return _generate_with_hf(
            model_id=hf_model,
            token=token,
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
        )

    # Local fallback path
    pipe = _get_local_pipeline(local_model)
    outputs = pipe(
        prompt,
        max_new_tokens=max_new_tokens,
        do_sample=False,   # greedy decoding for speed and determinism
        num_beams=1,
    )
    try:
        return outputs[0]["generated_text"].strip()
    except Exception:
        return str(outputs)

def _generate_with_hf(
    model_id: str,
    token: str,
    prompt: str,
    max_new_tokens: int,
    temperature: float,
    timeout_seconds: int = 60,
) -> str:
    try:
        import requests
    except Exception as exc:  # pragma: no cover
        raise RuntimeError("The 'requests' package is required for Hugging Face backend.") from exc

    url = f"https://api-inference.huggingface.co/models/{model_id}"
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/json",
        "Content-Type": "application/json",
    }
    payload: dict[str, Any] = {
        "inputs": prompt,
        "parameters": {
            "max_new_tokens": max_new_tokens,
            "temperature": temperature,
            "do_sample": False,
            "return_full_text": False,
        },
        "options": {"use_cache": True, "wait_for_model": True},
    }

    start = time.time()
    while True:
        resp = requests.post(url, headers=headers, data=json.dumps(payload), timeout=timeout_seconds)
        if resp.status_code == 200:
            data = resp.json()
            # text-generation returns a list of dicts with 'generated_text'
            if isinstance(data, list) and data and isinstance(data[0], dict):
                return str(data[0].get("generated_text", "")).strip()
            # sometimes it returns dict with 'generated_text'
            if isinstance(data, dict) and "generated_text" in data:
                return str(data.get("generated_text", "")).strip()
            return str(data)
        if resp.status_code == 503 and (time.time() - start) < timeout_seconds:
            # Model loading; brief wait and retry
            time.sleep(2.0)
            continue
        try:
            err = resp.json()
        except Exception:
            err = {"error": resp.text}
        if resp.status_code == 404:
            raise RuntimeError(
                "HF API error 404: Model not found or gated/private.\n"
                "- Verify the model id (e.g., 'ibm-granite/granite-8b-instruct').\n"
                "- On the model page, request/accept access if required.\n"
                "- Ensure your token has access permissions."
            )
        raise RuntimeError(f"HF API error {resp.status_code}: {err}")
