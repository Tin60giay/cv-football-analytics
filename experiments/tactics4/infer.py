"""Cache single-view NBJW predictions using the upstream SoccerNet settings."""
from data4 import *
import torch, yaml, json
from nbjw_calib.model.cls_hrnet import get_cls_net
from nbjw_calib.model.cls_hrnet_l import get_cls_net as get_lines
from nbjw_calib.utils.utils_heatmap import (get_keypoints_from_heatmap_batch_maxpool as peaks,
    get_keypoints_from_heatmap_batch_maxpool_l as ends, coords_to_dict)

@torch.inference_mode()
def run(name, source=None, clips=clips, frames=frames, out=out):
    cfg = yaml.safe_load((sn/'sn_gamestate/configs/modules/pitch/nbjw_calib.yaml').read_text())
    line = name=='SV_lines'
    model = get_lines(cfg['cfg_l']) if line else get_cls_net(cfg['cfg'])
    model.load_state_dict(torch.load(root/'weights'/name,map_location='cpu',weights_only=True))
    model.eval().cuda().half()
    if source is None: source = Source()
    for s in clips:
        path = out/f'{s}_{name}.json'
        if path.exists(): continue
        results = []
        for i in range(0,len(frames),4):
            rgb = np.stack([source.read(s,f)[:,:,::-1] for f in frames[i:i+4]])
            x = torch.from_numpy(rgb).permute(0,3,1,2).cuda().half()/255
            h = model(x)[:,:-1].float()
            pts = (ends if line else peaks)(h)
            results.extend(coords_to_dict(pts,0.2983 if line else 0.1449))
        path.write_text(json.dumps(results))
        print(name,s,len(results),flush=True)

if __name__=='__main__':
    for name in sys.argv[1:] or ['SV_kp','SV_lines']:
        run(name)
