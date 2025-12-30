학습 중 evaluation이 inference.py와 동일하게 작동하지 않았음을 확인함

unsloth inference 시에도 model.eval을 명시적으로 호출해야하나?

---

또 다른 padding tokens problems: Silent Tokens, Loud Effects: Padding in LLMs[2025]

Padding tokens are widely used in large language models (LLMs) to equalize sequence lengths during batched inference. While they should be fully masked, implementation errors can cause them to influence computation, and the extent of this influence is not well understood. We systematically study this effect across three open-source model families (Llama, Gemma, Qwen), inserting controlled amounts of padding and evaluating outcomes along four axes: activations, generation quality, bias, and safety. Even small amounts of padding shift hidden representations, degrade quality in smaller models, alter bias in unpredictable ways, and weaken safety guardrails. These findings demonstrate that padding is not a harmless detail but a robustness risk that must be carefully handled in deployment.

In this work, we conduct a systematic study of padding effects on modern LLMs. We evaluate families of open-source models (Llama, Gemma, and Qwen) under controlled amounts of pad tokens, and quantify their influence across four axes: (1) internal activations, (2) generation quality, (3) social bias, and (4) safety. Our findings show that even a handful of padding tokens can perturb hidden representations, shift output distributions, amplify bias, and weaken safety guardrails. **These results challenge the assumption that padding is inert at inference time and highlight the importance of explicit padding regulation in deployment pipelines.**