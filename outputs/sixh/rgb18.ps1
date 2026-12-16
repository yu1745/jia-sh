$ErrorActionPreference='Stop'
$py='C:/Users/wangyu/miniforge3/envs/torch_cuda/python.exe'
foreach ($pre in 1,0) {
 & $py -u -B outputs/sixh/fit.py "rgb18_$pre" --arch rgb18 --init best --pretrained $pre --steps 1600 --every 400 --lr 0.000018 --train 70 --extra 70 --travel 80 --diverse 80 --old 40 --tail 1 --seed 3182 --depth 1.12 --local 0.5 --ema 0.05 --reverse 0.36 --color 1 --soft 1 --project 0.31 --prob 0.46 *> "work/sixh/rgb18_$pre.log"
 if ($LASTEXITCODE -ne 0){exit 1}
}
