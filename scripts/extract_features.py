"""Extract frozen encoder features for a caller-owned media manifest."""
from pathlib import Path
import argparse,json,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from flag2027.encoders import FEATURE_DIMENSIONS, read_manifest, extract_manifest
from flag2027.encoders.pipeline import ENCODER_KEYS, config_path


STANDARD_WEIGHT_DEFAULTS = {
    'facenet': 'weights/facenet/20180402-114759-vggface2.pt',
    'wespeaker': 'weights/wespeaker/avg_model',
}
DIRECTORY_WEIGHTS = {'peav', 'arcface', 'dinov2', 'whisper13'}
REQUIRED_FILES = {
    'arcface': ('det_10g.onnx', 'w600k_r50.onnx'),
    'whisper13': ('encoder.safetensors', 'config.json', 'preprocessor_config.json'),
}


def check_weights(config, names):
    missing = []
    for name in names or ENCODER_KEYS:
        settings = config[name]
        value = settings.get('weights', STANDARD_WEIGHT_DEFAULTS.get(name))
        if value is None:
            raise ValueError(f'Missing weights setting for encoder {name}')
        path = config_path(value)
        exists = path.is_dir() if name in DIRECTORY_WEIGHTS else path.is_file()
        if not exists:
            missing.append((name, str(value)))
            continue
        for filename in REQUIRED_FILES.get(name, ()):
            if not (path / filename).is_file():
                missing.append((name, str(Path(value) / filename)))
    if missing:
        paths = ', '.join(path for _, path in missing)
        names = ' '.join(dict.fromkeys(name for name, _ in missing))
        raise FileNotFoundError(f'Missing weights: {paths}. Run: python scripts/download_weights.py --only {names}')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--config',type=Path,default=Path(__file__).resolve().parents[1]/'configs/encoders.example.json')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--encoders',nargs='+',choices=['peav','facenet','wespeaker','imagebind','arcface','dinov2','whisper13'])
    parser.add_argument('--validate-only',action='store_true',help='Check manifest/schema without importing or executing model frameworks')
    args=parser.parse_args();rows=read_manifest(args.manifest)
    config=json.loads(args.config.read_text(encoding='utf-8'))
    if args.validate_only:
        print(json.dumps({'manifest_rows':len(rows),'dimensions':FEATURE_DIMENSIONS,'models_executed':False},indent=2));return
    check_weights(config, args.encoders)
    result=extract_manifest(rows,config,args.output,args.device,args.encoders)
    args.output.with_suffix('.contract.json').write_text(json.dumps(result,indent=2),encoding='utf-8')

if __name__=='__main__':main()
