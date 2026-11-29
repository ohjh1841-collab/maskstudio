#!/bin/bash
# 보완 1-후속 · 2 · 3단계 한 번에 실행 (중간에 끊겨도 다시 실행하면 이어서 진행). 끝나면 GitHub에 자동 업로드.
cd "$(dirname "$0")"
PY=/opt/miniconda3/envs/torchlitho/bin/python
LOG=app/validation/results_stdout_all.txt
echo "=== 시작 $(date)" >> $LOG
$PY app/validation/suite4.py >> $LOG 2>&1; echo "suite4 exit=$?" >> $LOG
(cd benchmark/iccad13 && $PY pareto.py) >> $LOG 2>&1; echo "pareto exit=$?" >> $LOG
echo "=== 끝 $(date)" >> $LOG
git add -A && git commit -q -m "보완 1-후속·2·3: 161 px 새 기준 재실험, 마스크 오차 고려 최적화, 정확도–강건성 곡선" && git push && git log -1 --oneline | tee -a $LOG
