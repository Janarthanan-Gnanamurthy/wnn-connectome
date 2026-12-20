| # | date | zip | architecture | params | weights | labels | pretrain ep / batch | fine-tune | H total | H non-fine | H coarse | all-valid non-fine (pretrain) | train fit | LB | run min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | MISSING | calibrated baseline (name missing) | starter baseline | MISSING | onnx | hard | MISSING / MISSING | none | MISSING | MISSING | MISSING | MISSING | MISSING | **0.65040** | MISSING |
| 2 | <=10-26 (not recorded) | resgru_auxiliary epoch5 (ORT) | 2x128 joint train+R | MISSING | fp32 ORT | hard | 5 / 16 | none (joint) | 0.67195 | MISSING | MISSING | MISSING | MISSING | **0.65662** | 58.70 |
| 3 | <=10-26 (not recorded) | checkpoint_best EMA e7 (ORT) | 2x128 joint | MISSING | fp32 ORT | hard | 7 / 16 | none (joint) | 0.67403 | MISSING | MISSING | MISSING | MISSING | **0.65605** | MISSING |
| 4 | 10-26 | solc_epoch5.zip | 2x128 joint | MISSING | fp32 C legacy | hard | 5 / 16 | none (joint) | 0.67197 | MISSING | MISSING | MISSING | MISSING | **0.65662** | 16.85 |
| 5 | 10-26 | solc_ftT0_lr1e4_fp32.zip | 2x128 highway | 0.334M | fp32 C legacy | hard | 5 / 32 | R lr1e-4 e6/6 | 0.67357 | MISSING | 0.4289 | MISSING | MISSING | **0.65765** | 17.77 |
| 6 | 10-27 | solc_D1distill_ftH_fp32.zip | 2x128 highway | 0.334M | fp32 C legacy | C4+LAe2e | 5 / 32 | R lr1e-4 e6/6 | 0.67671 | 0.6000 | 0.4353 | MISSING | 0.5376 | **0.65980** | 16.78 |
| 7 | 10-27 | solc_W256distill_ft3_fp16.zip | 2x256 highway | 1.190M | fp16 C legacy | C4+LAe2e | 7 / 64 | R lr1e-4 e3/6 | 0.67979 | MISSING | 0.4382 | 0.6015 | MISSING | **0.66235** | 27.20 |
| 8 | 10-27 | solc_W256distill_final6e3_fp16.zip | 2x256 highway | 1.190M | fp16 C legacy | C4+LAe2e | 7 / 64 | ALL valid lr1e-4 e3/6 | MISSING | MISSING | MISSING | 0.6015 | MISSING | **0.66156** | 30.27 |
| 9 | 10-28 | solc_W256_rsemT6_blend_fp16.zip | 2x256 CTRL(5090) + RSEM T6 | MISSING | fp16 engine_rsem | C4+LAe2e | 7 / 64 | R lr1e-4 e3 + e5 | 0.68187 | MISSING | MISSING | MISSING | MISSING | **0.66220** | 60.35 |
| 10 | 10-28 | solc_W256distill_final6_lr5e5_fp16.zip | 2x256 highway | 1.190M | fp16 C legacy | C4+LAe2e | 7 / 64 | ALL valid lr5e-5 e6/6 | MISSING | MISSING | MISSING | 0.6015 | MISSING | **0.66135** | 28.18 |
| 11 | 11-05 | solc_H128proto_e13_fp16.zip | 2x128 highway (+proto head in ft) | 0.334M | fp16 C legacy | C4+LAe2e | 5 / 32 | R 10 ep lr1e-4 + 3 ep warm restart | 0.68249 | MISSING | 0.4429 | MISSING | 0.5376 | **0.65554** | MISSING |
| 12 | 11-05 | g256p_ft_ep3.zip (user's own pipeline) | 2x256 highway, own features | 1.160M | own C engine | hard (unless --soft) | MISSING / MISSING | own R' lr1.4e-4 bs128 e3 | MISSING | MISSING | MISSING | MISSING | MISSING | **0.65475** | MISSING |
| 13 | 11-06 | solc_W256distill_chunk2000_ft6_fp16.zip | 2x256 highway | 1.190M | fp16 C legacy | C4+LAe2e | 7 / 64 | R lr1e-4 chunk2000 e6/6 | 0.68055 | MISSING | 0.4416 | 0.6015 | MISSING | **0.65950** | MISSING |
| 14 | 11-07 | solc_W256L3_ft2_fp16.zip | 3x256 highway | 1.717M | fp16 engine2 | C4+LAe2e | 7 / 64 | R lr1e-4 e2/6 | 0.67979 | MISSING | 0.4383 | 0.6026 | 0.5160 | **0.66366** | 38.78 |
| 15 | 11-07 | solc_W256L4_ft2_fp16.zip | 4x256 highway | 2.244M | fp16 engine2 | C4+LAe2e | 7 / 64 | R lr1e-4 e2/6 | 0.67968 | MISSING | 0.4388 | 0.6022 | 0.5138 | **0.66435** | 54.18 |
| 16 | 11-07 | solc_W256L3e12_ft2_fp16.zip | 3x256 highway | 1.717M | fp16 engine2 | C4+LAe2e | 12 / 64 | R lr1e-4 e2/6 | 0.67956 | MISSING | MISSING | 0.6027 | 0.4981 | **0.66194** | 37.35 |
| 17 | 11-08 | solc_BT_L3H320_ft2_e3i8.zip | 3x320 highway | 2.637M | int8 engine3 | Big2+LAe2e | 7 / 64 | R lr1e-4 e2/6 | 0.68034 | 0.6057 | 0.4435 | 0.6043 | 0.5038 | **0.66505** | 42.52 |
| 18 | 11-08 | solc_W256L4_ft2_e3i8.zip | 4x256 highway | 2.244M | int8 engine3 | C4+LAe2e | 7 / 64 | R lr1e-4 e2/6 | 0.67969 | MISSING | 0.4388 | 0.6022 | 0.5138 | **0.66431** | 41.70 |
| 19 | 11-08 | solc_BT_L4H256_ft2_e3i8.zip | 4x256 highway | 2.244M | int8 engine3 | Big2+LAe2e | 7 / 64 | R lr1e-4 e2/6 | 0.68011 | 0.6052 | 0.4424 | 0.6039 | 0.5060 | **0.66439** | 40.10 |
| 20 | 11-08 | solc_TD_TD97_L3H320_ft2_e3i8.zip | 3x320 highway | 2.637M | int8 engine3 | Big2+TD97 | 7 / 64 | R lr1e-4 e2/6 | 0.68125 | 0.6053 | 0.4435 | 0.6027 | 0.5077 | **0.66453** | 46.27 |
| 21 | 11-08 | solc_BLK_RSI1_ft2_e3i8.zip | 3x384 resscale(init 1) | 2.870M | int8 engine3 | Big2+LAe2e | 7 / 64 | R lr1e-4 e2/6 | 0.67895 | 0.6027 | 0.4375 | 0.6031 | 0.5058 | **0.66425** | 47.62 |
| 22 | 11-09 | solc_HS_HS2_ft2_e3q8.zip | two-speed fast 3x256 + slow 3x384 | 5.568M | int8 (q8) engine3 API5 | Big2+LAe2e | 7 / 64 | R lr1e-4 e2/6 | 0.68168 | 0.6051 | 0.4424 | 0.6039 | 0.5020 | **0.66419** | 40.18 |
| 23 | 11-09 | solc_LAB_L3H352b128_ft2_e3i8.zip | 3x352 highway | 3.171M | int8 engine3 | Big2+LAe2e | 7 / 128 | R lr1e-4 e2/6(stop 3) | 0.68217 | 0.6041 | 0.4407 | 0.6039 | 0.5051 | **0.66453** | 52.60 |
| 24 | 11-09 | solc_BT_L3H320_pre7_e3i8.zip | 3x320 highway | 2.637M | int8 engine3 | Big2+LAe2e | 7 / 64 | NONE | 0.67662 | 0.6011 | MISSING | 0.6043 | 0.5038 | **0.66195** | 45.52 |
| 25 | 11-09 | solc_TXC0_h128_ft3_fp16.zip | 2x128 highway | 0.334M | fp16 engine2 | Big2+LAe2e | 3 / 32 | R lr1e-4 e3/6(stop 3) | 0.67557 | 0.5975 | 0.4304 | MISSING | 0.5395 | **0.66066** | 12.43 |
| 26 | 11-10 | solc_BT_L3H320_ft2_e3q4wr.zip | 3x320 highway | 2.637M | int4 Wx/Rh + int8 rest | Big2+LAe2e | 7 / 64 | R lr1e-4 e2/6 | 0.68009 | 0.6053 | 0.4427 | 0.6043 | 0.5038 | **0.66499** | 34.78 |
