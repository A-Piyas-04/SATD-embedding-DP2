"""Score your own comments with a fine-tuned model.   python 09_predict.py aidev_masked "some comment" "another comment"
Models: human | aidev_masked. Needs the converted RoBERTa folder (see 00_convert_roberta.py) in ROBERTA_DIR.
The score only ranks comments (higher = more debt-like). These are weak research models: do not use them as a filter."""
import sys, torch
from transformers import RobertaModel
from common import *
c = torch.load(ROOT / f"06_models/roberta_{sys.argv[1]}.pt", weights_only=True); m = FT(); m.lab = np.array([0, 1])
m.top = RobertaModel.from_pretrained(ROB, add_pooling_layer=False).encoder; m.top.layer = m.top.layer[8:]
m.top.load_state_dict({k: v.float() for k, v in c["top"].items()}); m.top.eval(); m.head = torch.nn.Linear(768, 2); m.head.load_state_dict(c["head"])
for t, s in sorted(zip(sys.argv[2:], m.score([strip_markers(clean(t)) for t in sys.argv[2:]])), key=lambda x: -x[1]): print(f"{s:7.2f}  {t}")
