"""
Configuration class for CycleLLM training
"""

# Model options:
# unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit (chat_template = "llama-3")
# unsloth/Llama-3.3-70B-Instruct-bnb-4bit (chat_template = "llama-3.1")
# unsloth/Qwen2.5-7B-Instruct-bnb-4bit (chat_template = "qwen-2.5")
# unsloth/gpt-oss-20b-unsloth-bnb-4bit (chat_template = None)
# unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF

class BaseConfig:
    """
    Supervised Translation Learning Configuration
    """

    # ==================== Model ====================
    model_name = "unsloth/Mistral-Small-3.2-24B-Instruct-2506-unsloth-bnb-4bit"
    chat_template = None  # None = 모델 내장 템플릿 사용
    max_seq_length = 512

    # ==================== LoRA ====================
    lora_r = 16
    lora_alpha = 16
    lora_dropout = 0.05
    lora_target_modules = [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ]

    # ==================== Training ====================
    num_iterations = 20
    samples_per_iteration = 128  # each direction
    epochs_per_iteration = 1
    train_batch_size = 4
    gradient_accumulation_steps = 4

    # ==================== Topics ====================
    topics_per_iteration = 10

    # ==================== Learning ====================
    learning_rate = 2e-5
    weight_decay = 0.01
    max_grad_norm = 0.5

    # ==================== Temperature ====================
    temp_schedule = {0: 0.7, 2: 0.7, 5: 0.7, 8: 0.7}
    eval_temperature = 0.7

    # ==================== Generation ====================
    max_new_tokens_explanation = 512
    max_new_tokens_translation = 512
    generation_batch_size = 128
    generation_log_max_pairs_per_iteration = None
    generation_log_config_snapshot_mode = 'once'
    generation_temp_stages = [0.7, 0.7, 0.7, 0.7]

    # ==================== Output format control ====================
    use_translation_tags = False

    # ==================== Paths ====================
    save_dir = "./checkpoints"
    log_dir = "./logs"

    use_wandb = False
    wandb_project = "cyclellm"

    hf_token_env = "HF_TOKEN"

    # ==================== Test Sentences ====================
    test_sentences_ko = [
        "오늘 날씨가 정말 좋네요",
        "이 음식은 맛이 끝내줍니다",
        "바젤 III 협약은 금융 시스템의 복원력을 높이기 위해 은행의 최소 보통주 자본 비율을 상향 조정하고, 단기 유동성 커버리지 비율(LCR) 준수를 의무화하여 자본의 질적 강화를 도모한다.",
        "CRISPR-Cas9 유전자 가위 기술은 특정 염기서열을 정밀하게 절단함으로써 유전병의 근본적 치료 가능성을 제시하지만, 표적 이탈 효과(off-target effect)와 배아 편집에 따른 윤리적 담론은 여전히 난제로 남아 있다.",
        "미국 내 정치적 양극화가 심화됨에 따라, 과거 민주당의 견고한 지지층이었던 러스트 벨트의 쇠퇴와 인구 통계학적 변화가 가속화되는 선 벨트 지역의 부상은 향후 대선의 핵심적 전략 변수로 작용하고 있다.",
        "디지털 자산 시장의 급격한 팽창에 대응하여 규제 당국은 투자자 보호를 위한 법적 프레임워크를 구축함과 동시에 기술 혁신을 저해하지 않는 수준의 균형 잡힌 샌드박스 정책 도입을 검토 중이다.",
    ]

    test_sentences_en = [
        "The weather is really nice today",
        "This food tastes amazing",
        "The Basel III Accord aims to strengthen the quality of capital by raising the minimum common equity capital ratio and mandating compliance with the Liquidity Coverage Ratio (LCR) to enhance the resilience of the financial system.",
        "While CRISPR-Cas9 gene-editing technology offers the potential for fundamental treatments of genetic disorders by precisely cleaving specific sequences, off-target effects and ethical discourses surrounding embryo editing remain significant challenges.",
        "As political polarization in the U.S. intensifies, the decline of the Rust Belt—formerly a solid Democratic stronghold—and the rise of the demographically shifting Sun Belt are serving as pivotal strategic variables in future presidential elections.",
        "In response to the rapid expansion of the digital asset market, regulatory authorities are establishing a legal framework for investor protection while considering the introduction of balanced sandbox policies that do not stifle technological innovation.",
    ]

    def __repr__(self):
        return f"{type(self).__name__}(model={self.model_name})"


class ExpAConfig(BaseConfig):
    """Default config (gpt-oss-20b)"""
    pass


class Llama70BConfig(BaseConfig):
    """
    Llama 3.3 70B config - optimized for large model on high-VRAM GPU
    Requires ~96GB+ VRAM
    """
    model_name = "unsloth/Llama-3.3-70B-Instruct-bnb-4bit"
    chat_template = None

    # Training - larger batches for 70B
    num_iterations = 20
    samples_per_iteration = 128
    epochs_per_iteration = 2
    train_batch_size = 8
    gradient_accumulation_steps = 4

    # Topics
    topics_per_iteration = 10

    # Generation - larger batches possible with 70B
    max_new_tokens_explanation = 512
    max_new_tokens_translation = 512
    generation_batch_size = 128


class ExpBConfig(BaseConfig):
    """Higher LoRA rank experiment"""
    lora_r = 32
    lora_alpha = 32


Config = ExpAConfig
