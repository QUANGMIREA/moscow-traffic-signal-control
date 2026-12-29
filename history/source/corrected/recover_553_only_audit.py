"""Resume the locked 5.53 audit with native Python scalars for statistics.stdev."""
import json
import os
from pathlib import Path
import statistics
import traceback

import numpy as np
import run_revision_553_only as runner
import revision_553_554_report as reporting

c, r = runner.c, runner.r
BASE, STAGE = runner.BASE, runner.STAGE


def native_stdev(values):
    return statistics.stdev([v.item() if isinstance(v, np.generic) else v for v in values])


def run():
    c.validate_sources(c.read(BASE/'PRECOMMITMENT.json'))
    scope=c.read(BASE/'SCOPE_5_53_ONLY.json')
    c.need(c.sha(Path(runner.__file__))==scope['runner_sha'], 'Frozen scope runner drift')
    c.need(c.sha(c.ROOT/'tests/resume_revision_553_only.ps1')==scope['resume_script_sha'], 'Frozen scope resume drift')
    c.need(len(list((STAGE/'final').glob('*/result.json')))==2100, 'Final grid not complete')
    c.need(len(list((STAGE/'models').glob('*/model.json')))==25, 'Training grid not complete')
    for dtype in (np.int64,np.float64):
        sample=np.array([1,2,7,9],dtype=dtype)
        c.need(native_stdev(sample)==statistics.stdev([1,2,7,9]),'Scalar compatibility regression')
    recovery={'status':'PASS_COMPATIBILITY_TEST',
          'cause':c.read(BASE/'blocker_5_53.json'),
          'correction':'Convert NumPy scalars to native Python equivalents at statistics.stdev boundary; identical sample standard-deviation formula and all frozen statistical settings.',
          'source_sha256':c.sha(Path(__file__)),
          'frozen_report_sha256':c.sha(Path(reporting.__file__)),
          'final_runs_before_recovery':2100,'training_models_before_recovery':25,
          'method':'Revalidate all existing development and final run provenance, checkpoints, and metrics. No simulation or training jobs permitted during recovery.'}
    c.put(STAGE/'audit_recovery.json',recovery)
    original_attempt=r.attempt
    def saved_attempt(stage,category,name,cfg):
        c.need((stage/category/name).exists(),f'Unexpected missing existing result {category}/{name}')
        return original_attempt(stage,category,name,cfg)
    r.attempt=saved_attempt
    reporting.stdev=native_stdev
    r.status(53,'audit_recovery',2100,2100,detail='Revalidating stored results with type compatibility correction')
    runner.execute()


if __name__=='__main__':
    lock=BASE/'runner.lock'
    with lock.open('x',encoding='utf8') as f: json.dump({'pid':os.getpid()},f)
    try: run()
    except Exception as e:
        traceback.print_exc()
        r.save(BASE/'audit_recovery_failure.json',{'exception':repr(e),'traceback':traceback.format_exc()})
        r.status(53,'blocked',2100,2100,str(e),state='PARTIAL')
        raise
    finally: lock.unlink()
