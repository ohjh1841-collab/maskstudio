# Claude Code 지시문 — K 단계 실행 + GitHub 올리기

아래 한 줄을 실행하고 끝나면 "끝났다"고만 보고해 줘. 코드는 고치지 말 것. (1~3분)

cd ~/Documents/Capstone/TorchLitho/MaskStudio_v12_web && /opt/miniconda3/envs/torchlitho/bin/python app/validation/suite2.py --only K > app/validation/results_stdout_4.txt 2>&1; echo "exit=$?" >> app/validation/results_stdout_4.txt; git add -A && git commit -q -m "v12 신뢰성 보강: 가장자리 영향권, 독립 계산기 원인 소거, 아화소 CD·MEEF, 몬테카를로 수렴" && git push && git log -1 --oneline
