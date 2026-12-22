"""Context-distillation loss (paper Eq. 3) with a top-k teacher distribution."""
import torch
import torch.nn.functional as F


def topk_distill_loss(student_logits, teacher_ids, teacher_logprobs, mask):
    """KL(teacher || student) up to a constant, using the teacher's top-k tokens.

    student_logits:   [N, T, V]
    teacher_ids:      [N, T, k]  token ids of the teacher's top-k
    teacher_logprobs: [N, T, k]  teacher log-probs of those tokens (full-vocab normalized)
    mask:             [N, T]     1 for answer positions to train on
    Returns the mean over masked positions of  -sum_k p_teacher(k) * log q_student(k).
    """
    logq = F.log_softmax(student_logits.float(), dim=-1)
    logq_k = logq.gather(-1, teacher_ids.long())
    p = teacher_logprobs.float().exp()
    per_tok = -(p * logq_k).sum(-1)
    mask = mask.float()
    return (per_tok * mask).sum() / mask.sum().clamp(min=1)


def next_token_loss(student_logits, target_ids, mask):
    """Ablation objective: plain cross-entropy on the sampled answer tokens."""
    logq = F.log_softmax(student_logits.float(), dim=-1)
    nll = -logq.gather(-1, target_ids.long()[..., None])[..., 0]
    mask = mask.float()
    return (nll * mask).sum() / mask.sum().clamp(min=1)
