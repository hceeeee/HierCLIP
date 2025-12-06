import os, time, subprocess, sys
LOG = sys.argv[1] if len(sys.argv) > 1 else 'train_auto.log'
EVAL_CMD = [
    '/mnt/disk1new/lhz/envs/hierclip/bin/python',
    'evaluate.py',
    '--config', 'configs/cifar100_hierclip.yaml',
    '--checkpoint', 'outputs/cifar100/best_model.pt',
]
marker = 'Saved checkpoint to outputs/cifar100/best_model.pt'
last_size = 0
while True:
    if not os.path.exists(LOG):
        time.sleep(10)
        continue
    try:
        with open(LOG, 'rb') as f:
            data = f.read()
        text = data.decode('utf-8', errors='ignore')
    except Exception:
        time.sleep(10)
        continue
    if marker in text:
        # Run evaluation once and append to auto_eval.log
        with open('auto_eval.log', 'ab') as out:
            out.write(b'\n[AutoEval] Triggered by checkpoint save.\n')
            proc = subprocess.Popen(EVAL_CMD, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            stdout, _ = proc.communicate()
            out.write(stdout)
        break
    time.sleep(30)
