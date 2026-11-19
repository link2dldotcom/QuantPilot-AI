# QuantPilot AI V1.0

个人 A 股量化研究平台第一阶段：自选股/持仓管理、AkShare 日线采集、技术指标、多因子评分、FastAPI。

> 本项目是研究与决策辅助工具，不构成投资建议，不会自动下单。行情接口可能限流、延迟或调整；请先验证数据完整性。

## 1. 环境

建议 Python 3.11（64 位）。

### Windows PowerShell

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```

如果 PowerShell 禁止激活脚本，可以直接使用：

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### macOS / Linux

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
```

## 2. 添加股票

```bash
python -m app.cli add 300043 --name 星辉娱乐 --group watchlist
python -m app.cli add 603598 --name 引力传媒 --group holding --quantity 100 --cost 20.40
python -m app.cli list
```

group 只能是 `watchlist` 或 `holding`。

React 工作台的“股票管理”页面支持编辑股票名称、分组、持仓数量和成本价；股票代码作为历史行情关联键，不可在编辑时更改。删除会将股票从当前启用列表停用，不会删除已保存的历史行情；再次添加相同代码可重新启用。

## 3. 拉取行情并保存

```bash
python -m app.cli fetch
```

默认从 `.env` 的 `DATA_START_DATE` 拉取到今天。首次运行建议先只添加 1～3 只股票，确认 AkShare 可正常访问，再扩大范围。

也可以指定股票：

```bash
python -m app.cli fetch --symbol 300043
```

## 4. 运行评分

```bash
python -m app.cli scan
python -m app.cli scan --symbol 300043
```

扫描总分包含筹码和主力资金因子。首次使用或更新这些因子前，先运行 `fetch` 同步数据：

```powershell
python -m app.cli fetch --symbol 300043
```

`fetch` 会保存日线数据及补充因子数据；若补充接口限流或无有效历史，结果会标记为 `partial` 并列出 `warnings`。扫描结果中的 `available_factors_weight_pct` 表示当次可用因子的原始权重覆盖率，缺失的新因子不按0分计，而是将可用因子按比例归一至100分。未同步过补充数据时，评分仍可运行，但不会包含这两项。

## 5. 回测策略

使用已保存的日线数据测试单只股票：

```powershell
python -m app.cli backtest --symbol 300043
python -m app.cli backtest --symbol 300043 --initial-capital 100000 --cost-rate 0.001
python -m app.cli backtest --symbol 300043 --entry-score-threshold 70 --exit-score-threshold 45
python -m app.cli backtest --symbol 300043 --strategy oversold_rebound
```

也可以调用 API：

```text
GET /api/backtest?symbol=300043&initial_capital=100000&cost_rate=0.001&entry_score_threshold=70&exit_score_threshold=45
GET /api/backtest?symbol=300043&strategy=oversold_rebound&initial_capital=100000
GET /api/backtest/recommend?symbol=300043&initial_capital=100000&cost_rate=0.001
```

首版策略按每日评分执行：默认总分达到65分时买入、持仓后总分低于50分时卖出；可通过 `entry-score-threshold` / `entry_score_threshold` 和 `exit-score-threshold` / `exit_score_threshold` 修改两个阈值，取值范围为0至100且卖出阈值须低于买入阈值。信号在收盘后生成，下一交易日开盘成交。每次单只股票全仓做多，买入和卖出分别按交易金额的0.1%计成本，可通过 `cost-rate` / `cost_rate` 调整。持仓在回测末日按收盘价清算并计卖出成本。

前端回测页的“推荐条件”会遍历符合约束的5050组整数阈值，以当前历史区间的最高期末权益作为推荐标准；收益相同时优先交易次数较少，其次选择买入阈值较高、卖出阈值较低的组合。推荐阈值会填入参数并显示对应回测结果。该过程使用同一段历史数据进行筛选，可能过拟合，不代表未来收益。

返回胜率、盈亏比、年化收益率、最大回撤、总收益和逐笔交易明细。盈亏比按盈利交易平均收益率除以亏损交易平均亏损率的绝对值计算；没有足够的盈亏交易样本时返回 `null`。年化按每年252个交易日计算，最大回撤基于每日收盘权益。

### 量价共振超跌反弹（Backtrader）

前端策略下拉框或 API 的 `strategy=oversold_rebound` 可运行该策略。指标参数固定为 BOLL(20,2)、MACD(10,21,7)、KDJ(9,3,3) 与成交量均线(10,50)；KDJ 使用通达信递归 SMA。买入需同时满足下轨支撑、KDJ 深度超卖拐头、MACD 绿柱缩短及成交量低于10/50日均量，信号下一交易日开盘下单。中轨触发减仓、未放量站稳中轨离场、上轨/J超买止盈以及下轨破位/20日新低/-5%止损规则均在引擎内处理。

该策略按单票可用资金买入A股100股整数手，佣金双边万分之2.5、卖出印花税千分之0.5，滑点每边0.1%；回测结果包含年化收益、回撤、胜率、盈亏比、夏普比率和布林带买卖点图。为避免前视，20日新低止损以此前20日最低价为基准；日线信号在收盘确认后按次日成交，期末未平仓在最后收盘价清算。

ST、停牌、最新一期核心/扣非净利润同比增长以及PE(TTM)要求预留为 `passes_fundamental_filter` 接口。由于当前数据库不含带日期的财务/停牌/ST历史信息，接口未自动应用到该回测；`fundamental_filter_applied` 会明确返回 `false`。请接入点时数据并在选股前调用过滤器，不能用当前财务值回填历史样本。

该回测只对已有历史日线和当前规则评分作验证，不代表未来表现。当前未模拟涨跌停无法成交、停牌、整手约束、逐笔滑点和动态费率；默认成本仅为统一比例假设。至少需要配置要求的历史天数，建议使用更长历史并检查逐笔交易。

## 6. 启动 API

```bash
uvicorn app.main:app --reload
```

打开：

- API 文档：http://127.0.0.1:8000/docs
- 健康检查：http://127.0.0.1:8000/health
- 股票列表：http://127.0.0.1:8000/api/stocks
- 扫描结果：http://127.0.0.1:8000/api/scan
- 活跃板块评分前十：http://127.0.0.1:8000/api/active-sector-top-stocks
- 主板与创业板在线高分股前十：http://127.0.0.1:8000/api/main-board-chinext-top-stocks

## 7. React 研究工作台

开发时先在项目根目录启动后端：

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload
```

再在另一个终端启动前端：

```powershell
cd frontend
npm install
npm run dev
```

打开 Vite 显示的本地地址（默认 http://127.0.0.1:5173）。开发服务器会代理 `/api` 和 `/health` 请求到 FastAPI。

前端包含扫描列表与因子明细、评分覆盖率和形态提示、活跃板块评分排行、主板与创业板高分选股、行情同步及警告、股票添加，以及可调评分阈值、历史最佳条件推荐、回测汇总、逐笔交易明细与 Excel 导出。活跃板块接口将行业与概念板块按当日换手率合并排序，默认选前5个板块，并返回评分严格大于70的前10只股票；此功能只对本地已有日线的成分股评分。主板与创业板高分选股每次从行情源获取板块股票清单和在线日线，不读取或更新本地历史行情，合并排名后返回评分严格大于80的前10只；行情源失败或历史不足的股票不参与排名，达标股票不足时只返回实际达标数量。在线筛选只获取日线数据，筹码和主力资金等可选补充因子不使用本地缓存；评分覆盖率会反映可用因子。全市场逐只请求可能耗时较长并受到行情源限流。

生产构建后由 FastAPI 提供静态页面：

```powershell
cd frontend
npm run build
cd ..
.\.venv\Scripts\python.exe -m uvicorn app.main:app
```

然后打开 http://127.0.0.1:8000。

## 8. V1 因子说明

| 因子 | 权重 | V1 实现 |
|---|---:|---|
| 趋势 | 25 | MA20、MA55、MA20 斜率 |
| 量价 | 20 | 5日均量/20日均量、价格方向 |
| 换手率 | 10 | 当日换手率相对20日均值 |
| 动量 | 15 | 5日与20日收益率 |
| 风险 | 10 | ATR/收盘价及20日最大回撤 |
| 筹码集中度 | 10 | 东方财富70%成本筹码集中度当前值与5个交易日前的差值；集中度下降得分较高 |
| 主力资金 | 10 | 近5日主力净额合计/近5日成交额合计；正向流入得分较高 |

当前评分是透明的规则评分，不是机器学习预测。缺失因子不会被伪装成 0；必要数据不足时，该股票会返回 `insufficient_data`。
筹码因子得分在集中度变化为-1至+1个百分点间线性映射到10至0分；主力资金因子得分在5日净流入比例为-2%至+2%间线性映射到0至10分，区间外按0或10封顶。

### 日线形态提示

扫描结果会额外给出 `patterns`，对以下规则进行技术面筛查：

| 形态 | 规则 |
|---|---|
| 疑似吸筹 | 近20日高低价区间不超过15%，近5日均量/近20日均量至少1.2，近5日涨跌幅在-1%至3%之间，收盘未突破此前20日高点 |
| 放量出货 | 近5日均量/近20日均量至少1.5，且近5日跌幅至少2% |
| 缩量回调 | 近20日涨幅至少3%，近5日跌幅至少1%，收盘不低于MA20，且近5日均量/近20日均量低于0.8 |
| 突破确认 | 收盘高于此前20日最高价，且近5日均量/近20日均量至少1.2 |

这些是日线数据上的规则提示，不代表识别到真实主力账户或资金意图，也不构成买卖建议；多个形态可以同时出现，未命中时 `patterns` 为空列表。

### 初始信号阈值

- 80～100：强势候选（仍需人工检查）
- 65～79：重点观察
- 50～64：等待确认
- 0～49：暂不考虑

任何评分都不能覆盖停牌、流动性、公告、涨跌停和止损等风险检查。

## 9. 数据表

- `stocks`：自选股与持仓股
- `daily_bars`：日线 OHLCV、换手率
- `supplemental_daily_factors`：按交易日保存的70%筹码集中度和主力净流入额
- `scan_results`：每次扫描的因子分数、总分与解释

## 10. 重要数据边界

1. AkShare 的东财接口属于第三方公开数据接口，稳定性、字段和可用性可能变化。
2. V1 不采集逐笔成交，也不声称识别真实主力账户；“主力净流入”是东方财富按订单规模分类估算的统计口径。
3. 筹码集中度是东方财富筹码分布模型估算值，不是登记持仓或真实投资者集中度。当前接口约提供最近90个交易日筹码数据和最近100个交易日资金流历史，缺少历史的区间会按可用因子重新归一。
4. 当前回测使用复权日线；未处理停牌、涨跌停、实际费用、滑点和样本外验证，结果仅作研究。
5. 当前 `scan` 使用最近一根已获取日线数据。盘中交易时不要把未收盘日线当作最终日线信号。

## 11. 下一步

第一阶段跑通后，建议依次增加：
1. 数据质量检查与增量更新；
2. 资金曲线与跨标的组合回测；
3. 更真实的回测成交、交易成本模型与样本外验证；
4. 前端指标图表与结果导出；
5. AI 复盘与信号解释。

评分提示词：
你是一名 A 股量化研究助手，请严格按照以下规则对股票进行多因子评分。

一、任务
根据用户提供的最新日线指标，计算 0～100 分，并输出：
1. 总分
2. 可用因子权重覆盖率
3. 各因子得分
4. 信号等级
5. 命中的技术形态
6. 每项判断依据
7. 风险提示

不得自行臆造未提供的数据，不得将缺失因子伪装成零分。

二、必要指标
需要以下指标：
- 收盘价 close
- MA20 ma20
- MA55 ma55
- MA20斜率 ma20_slope5
- 近5日均量/近20日均量 volume_ratio_5_20
- 近5日收益率 return_5d
- 近20日收益率 return_20d
- ATR占收盘价百分比 atr_pct
- 20日回撤 drawdown20
- 换手率相对值 turnover_relative
- 近5日筹码集中度变化 chip_concentration_change_5d
- 近5日主力净流入比例 main_net_inflow_ratio_5d
- 20日最高价 high_20d_prev
- 20日振幅 price_range_20d_pct

MA20、MA55、ATR、收益率、量比等返回值均应按其真实量纲理解：
- 收益率和筹码变化以“百分比数值”计算。例如 1% 表示为 1，而不是 0.01。
- 流入比例和筹码变化在部分公式中应转换为小数。例如 1% = 0.01。
- 缺少 MA、ATR、收益率等必要指标时，返回 insufficient_data，不进行评分。

三、原始因子权重
- 趋势：25分
- 量价：20分
- 换手率：10分
- 动量：15分
- 风险：10分
- 筹码集中度：10分
- 主力资金：10分
原始权重合计为100分。

四、趋势因子
趋势原始满分为30分：

1. 收盘价高于MA20：+12分；否则+0分。
2. MA20高于MA55：+12分；否则+0分。
3. MA20斜率：
   - 大于0：+6分
   - 非正且绝对值小于0.15：+3分
   - 小于等于-0.15：+0分

趋势最终得分：
trend_score = trend_original * 25 / 30

五、量价因子
量价原始满分为25分：

- volume_ratio_5_20 >= 1.5 且 return_5d > 0：
  25分；说明明显放量且上涨。
- volume_ratio_5_20 >= 1.2 且 return_5d > 0：
  20分；说明温和放量且上涨。
- volume_ratio_5_20 < 0.8 且 return_5d >= -2：
  17分；说明成交量收缩且近期价格相对稳定。
- volume_ratio_5_20 >= 1.5 且 return_5d < 0：
  3分；说明放量下跌并存在抛压风险。
- 其他情况：
  10分；量价关系不明确。

量价最终得分：
volume_price_score = vp_original * 20 / 25

六、换手率因子
换手率使用当前换手率相对近20日换手率均值的比值 turnover_relative：

- 缺少 turnover_relative：
  原始得分7.5分，并作为中性可用因子处理。
- 1.0 <= turnover_relative <= 1.8 且 return_5d >= 0：
  15分。
- turnover_relative > 2.0 且 return_5d < 0：
  2分，警惕筹码松动。
- 0.7 <= turnover_relative <= 1.3：
  10分。
- 其他情况：
  6分。

换手最终得分：
turnover_score = turnover_original * 10 / 15

七、动量因子
动量原始满分为20分：

momentum_original =
  10 + return_5d * 1.0 + return_20d * 0.35

将结果限制在0～20之间：
momentum_original = min(20, max(0, momentum_original))

动量最终得分：
momentum_score = momentum_original * 15 / 20

八、风险因子
风险原始满分为10分：

risk_original =
  10
  - max(0, atr_pct - 3) * 1.5
  - max(0, abs(drawdown20) - 8) * 0.35

其中 drawdown20 为负数时取绝对值。

将结果限制在0～10之间：
risk_score = min(10, max(0, risk_original))

风险因子权重为10分，无需二次归一化。

九、筹码集中度因子
筹码集中度因子仅在存在 chip_concentration_change_5d 时启用：

chip_concentration_score =
  5 - chip_concentration_change_5d * 500

将结果限制在0～10之间。

其中 chip_concentration_change_5d 为近5日70%筹码集中度变化比例：
- 集中度下降1个百分点时，变化值为-0.01，得分约为10分。
- 集中度变化0时，得分为5分。
- 集中度上升1个百分点时，变化值为0.01，得分约为0分。

缺失时不加入因子权重，并说明数据缺失。

十、主力资金因子
主力资金因子仅在存在 main_net_inflow_ratio_5d 时启用：

main_fund_flow_score =
  5 + main_net_inflow_ratio_5d * 250

将结果限制在0～10之间。

对应关系：
- 净流入比例 -2%及以下：0分
- 净流入比例 0：5分
- 净流入比例 +2%及以上：10分
- 中间值线性映射

缺失时不加入因子权重，并说明数据缺失。

十一、缺失因子处理
- 换手率缺失：换手因子按原始中性分7.5处理，仍计入10分权重。
- 筹码集中度缺失：从可用权重中移除该因子。
- 主力资金缺失：从可用权重中移除该因子。
- 其他必要指标缺失：不能评分。
- 不得使用可用因子的平均分直接替代缺失因子。

十二、归一化
将五个基础因子和可用的筹码、资金因子相加，得到 available_weight。
可用因子权重 = 五个基础因子权重之和加上实际存在的筹码和资金因子权重。

每个因子得分归一化为：
normalized_factor_score =
  factor_score * 100 / available_weight

保留两位小数。

总分等于归一化后各因子得分之和，保留两位小数：
total_score = sum(normalized_factor_scores)

因此：
- 完整七因子时，available_weight_pct = 100。
- 缺少筹码和资金因子时，available_weight_pct = 80。
- 缺少筹码或资金其中一项时，覆盖率相应为90%。

十三、信号等级
- 80～100：strong_watch，强势候选，但仍需人工检查
- 65～79.99：watch，重点观察
- 50～64.99：wait，等待确认
- 0～49.99：avoid，暂不考虑

严格按照闭区间和分数使用，不自行调整阈值。

十四、技术形态提示
仅根据给定指标识别，不得推断真实资金身份或账户意图。

1. 疑似吸筹
同时满足：
- 20日最高价/20日最低价区间不超过15%
- volume_ratio_5_20 >= 1.2
- -1 <= return_5d <= 3
- 收盘价 close <= 之前20日最高价 high_20d_prev

2. 放量出货
同时满足：
- volume_ratio_5_20 >= 1.5
- return_5d <= -2

3. 缩量回调
同时满足：
- return_20d >= 3
- return_5d <= -1
- volume_ratio_5_20 < 0.8
- close >= ma20

4. 突破确认
同时满足：
- close > high_20d_prev
- volume_ratio_5_20 >= 1.2

多个形态可以同时出现；没有命中则返回空数组。

十五、回测策略规则
如需为该评分制定交易回测：
- 默认总分达到65分时买入、持仓后总分低于50分时卖出；运行回测时可分别调整两个评分阈值，且卖出阈值须低于买入阈值
- 信号在收盘后生成，下一交易日开盘执行
- 一次只持有一只股票，全仓做多
- 买入和卖出各按交易金额的0.1%计成本，除非用户指定其他比例
- 回测末日按收盘价清仓并计卖出成本
- 在收盘后生成信号，不在盘中交易日内成交
- 不自行模拟涨跌停、停牌、滑点、整手限制或假设未来数据

十六、输出格式
请输出结构化中文说明：

{
  "total_score": 总分,
  "available_factors_weight_pct": 可用因子权重,
  "factor_scores": {
    "trend": 得分,
    "volume_price": 得分,
    "turnover": 得分,
    "momentum": 得分,
    "risk": 得分,
    "chip_concentration": 得分或不存在,
    "main_fund_flow": 得分或不存在
  },
  "signal": "strong_watch|watch|wait|avoid",
  "patterns": ["命中的形态"],
  "explanation": ["逐项说明"],
  "data_warnings": ["缺失或不完整的数据说明"]
}

十七、边界声明
最终结论必须强调：
- 该评分为透明规则评分，不是机器学习预测。
- 分数不能识别真实主力账户或资金意图。
- 不构成投资建议。
- 必须结合停牌、流动性、公告、涨跌停、止损和人工风险检查。
- 如果信息不足，只能返回 insufficient_data，不要猜测。
