# Claude Code 지시문 — 보완 1단계 후속 (넓은 영역 ILT 재최적화)

아래 한 줄을 실제로 실행하고, 마지막에 출력되는 커밋 번호를 알려줘. 코드는 고치지 말 것. (예상 10~20분, L·M은 이미 있어 건너뜀)

cd ~/Documents/Capstone/TorchLitho/MaskStudio_v12_web && /opt/miniconda3/envs/torchlitho/bin/python app/validation/suite3.py --only N > app/validation/results_stdout_6.txt 2>&1; echo "exit=$?" >> app/validation/results_stdout_6.txt; git add -A && git commit -q -m "보완 1단계 후속: 넓은 영역(161 px) ILT 재최적화와 화면" && git push && git log -1 --oneline
