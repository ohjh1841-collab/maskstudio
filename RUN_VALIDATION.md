# Claude Code 지시문 — v12 검증 묶음 2차 실행 (B 재시도 + E·F 추가)

MaskStudio_v12_web 폴더에서 아래 한 줄을 실행하고, 끝나면 "끝났다"고만 보고해 줘. 코드는 고치지 말 것. (이미 끝난 A·C·D는 자동으로 건너뜀)

cd ~/Documents/Capstone/TorchLitho/MaskStudio_v12_web && /opt/miniconda3/envs/torchlitho/bin/python app/validation/suite.py --only B,E,F > app/validation/results_stdout_2.txt 2>&1; echo "exit=$?" >> app/validation/results_stdout_2.txt

예상 소요: 10~15분.
