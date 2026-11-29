"""Optional: pip install onnx onnxruntime. Run after experiments.py."""
from pathlib import Path
import numpy as np
import torch
from experiments import TinyUNet, data
import onnxruntime as ort
import onnx
root=Path(__file__).resolve().parent/'figures'
m=TinyUNet().eval(); m.load_state_dict(torch.load(root/'tiny_unet.pt',map_location='cpu',weights_only=True))
x=torch.from_numpy(data(1,2026)[0].transpose(0,3,1,2))
path=root/'tiny_unet.onnx'
torch.onnx.export(m,x,str(path),input_names=['image'],output_names=['logits'],opset_version=17,dynamo=False)
onnx.checker.check_model(onnx.load(path))
sess=ort.InferenceSession(str(path),providers=['CPUExecutionProvider'])
a=sess.run(['logits'],{'image':x.numpy()})[0]
with torch.inference_mode(): b=m(x).numpy()
print('max abs error:',np.max(np.abs(a-b)))
print('pixel label agreement:',np.mean(a.argmax(1)==b.argmax(1)))
np.testing.assert_allclose(a,b,rtol=1e-3,atol=1e-4)
