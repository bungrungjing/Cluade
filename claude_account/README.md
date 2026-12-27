# Claude 재량 계좌 (그림자, 가상 돈) — 2026-12-27 시작

사용자 요청(2026-12-27): 그림자 장부 종목을 Claude가 재량으로 사고팔아 수익률을 기록하고, 데이터를 따로 저장해 나중에 AI 자동매매를 만들 때 쓴다.

## 운영 규칙 (기록 후 수정 금지)
- 시작 자금: 가상 10,000달러. 수수료 0, 소수점 주식 허용, 공매도·레버리지 없음.
- 대상: v6.2 후보(4트랙)와 그 외 Claude가 고른 미국 주식. Anthropic 관련사(SPCX·NVDA·GOOGL·AMZN 등)도 포함(사용자 결정 2026-12-27). 단 이해충돌 태그 'coi'를 붙여 나중에 따로 성적을 볼 수 있게 함.
- 결정 시점과 체결을 분리(미래 정보 금지): 결정은 기록 시각까지의 정보로만 하고, 체결은 그 다음 정규장 기준.
  - 시장가 결정 → 다음 정규장 시가. 지정가 → 다음 정규장부터 장중 저가(매수)/고가(매도)가 닿으면 지정가(갭이면 시가).
  - 종가 기준 조건(손절 등) → 다음 정규장 시가.
- 결정마다 이유·확신도·규칙 태그·시장 상황을 함께 기록(나중에 학습 데이터로 사용).
- 판단 틀: 핵심규칙 v6.2(막스 틀) + 재량. 규칙과 다르게 할 때는 'override' 태그와 이유를 남긴다.
- 갱신: Claude가 대화나 예약 작업에서 깨어날 때만(실시간 아님). 갱신 시 가격 확인 → 체결 처리 → 새 결정 기록 → 일일 평가.

## 파일
- decisions.csv — 결정 기록(체결 전). 열: decision_id, decided_kst, ticker, action(buy/sell/limit_buy/limit_sell/cancel), amount_usd, qty, limit_px, exec_rule, reason, confidence(0~1), tags, context
- fills.csv — 체결 기록. 열: decision_id, fill_date, ticker, side, qty, px, note
- nav.csv — 일일 평가. 열: date, cash, positions_value, nav, ret_since_start, spy_ret, qqq_ret
- positions.csv — 현재 보유(체결 후 갱신)

## 비교 대상
SPY·QQQ, 그림자 장부 v6.2 A/B/C 그룹(claude/그림자장부_v6.2_2026-12-26.txt), 기존 shadow/ledger.csv(v3·섹터RSI).
