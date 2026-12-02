"""Auxiliary scorer fitting for cross-fitted revisit inputs."""
import torch
from torch.nn import functional as F
from oof_model import RevisitOOFScorer
from protocol_utils import loader, seed_all


def train(data, ids, args, epochs):
    seed_all(args.seed)
    model = RevisitOOFScorer(data.num_users, data.num_pois, data.vocab_sizes, data.d_llm,
                            args, data.device).to(data.device)
    model.text_floor = args.text_floor
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.decay)
    dl = loader(data, ids, args.seed, True)
    for _ in range(epochs):
        model.train()
        for batch in dl:
            opt.zero_grad(set_to_none=True)
            pred, cu, cp, ct, aux, _, seq, _ = model(data, batch)
            loss = F.cross_entropy(pred, batch['label'])+args.lambda_cl*(cu+cp)+args.lambda_text*ct+args.lambda_aux*aux+args.lambda_seq_cl*seq
            if not torch.isfinite(loss): raise FloatingPointError('nonfinite backbone loss')
            loss.backward()
            opt.step()
    return model


@torch.no_grad()
def collect(data, model, ids, seed, scores):
    model.eval()
    for batch in loader(data, ids, seed):
        pred = model(data, batch, compute_loss=False)[0]
        if not torch.isfinite(pred).all(): raise FloatingPointError('nonfinite logits')
        scores[batch['user_idx'].cpu().numpy()] = pred.cpu().numpy()
