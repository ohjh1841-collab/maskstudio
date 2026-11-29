"""공정성 보강: SimpleILT도 60회 돌려 MaskStudio 60회와 같은 반복 수로 비교. 결과: results/extra_simpleilt60.json"""
import json, time
import run as R
import pycommon.glp as glp
import pyilt.initializer as initializer
import pyilt.evaluation as evaluation
from pyilt.simpleilt import SimpleCfg, SimpleILT

def main():
    out = R.OUT / 'extra_simpleilt60.json'
    done = json.loads(out.read_text()) if out.exists() else {}
    cfg = SimpleCfg('./config/simpleilt512.txt'); cfg._config['Iterations'] = 60
    for idx in range(1, 11):
        if str(idx) in done:
            continue
        d = glp.Design(f'./benchmark/ICCAD2013/M1_test{idx}.glp', down=R.SCALE); d.center(512, 512, 128, 128)
        target, params = initializer.PixelInit().run(d, 512, 512, 128, 128)
        ref = glp.Design(f'./benchmark/ICCAD2013/M1_test{idx}.glp', down=1); ref.center(2048, 2048, 512, 512)
        t2048, _ = initializer.PixelInit().run(ref, 2048, 2048, 512, 512)
        t0 = time.time(); _, _, _, mk = SimpleILT(cfg, R.LITHO).solve(target, params)
        l2, pvb, epe, _ = evaluation.evaluate(mk.clone(), t2048, R.LITHO, scale=R.SCALE, shots=False)
        done[str(idx)] = dict(L2=l2, PVBand=pvb, EPE=epe, seconds=time.time() - t0)
        out.write_text(json.dumps(done, indent=1)); print(f'[test{idx}] simpleilt_60 L2 {l2:.0f} · PVBand {pvb:.0f} · EPE {epe:.0f}', flush=True)

if __name__ == '__main__':
    main()
