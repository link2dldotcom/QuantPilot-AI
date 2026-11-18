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
```

也可以调用 API：

```text
GET /api/backtest?symbol=300043&initial_capital=100000&cost_rate=0.001
```

首版策略按每日评分执行：总分达到65分时买入，持仓后总分低于50分时卖出；信号在收盘后生成，下一交易日开盘成交。每次单只股票全仓做多，买入和卖出分别按交易金额的0.1%计成本，可通过 `cost-rate` / `cost_rate` 调整。持仓在回测末日按收盘价清算并计卖出成本。

返回胜率、盈亏比、年化收益率、最大回撤、总收益和逐笔交易明细。盈亏比按盈利交易平均收益率除以亏损交易平均亏损率的绝对值计算；没有足够的盈亏交易样本时返回 `null`。年化按每年252个交易日计算，最大回撤基于每日收盘权益。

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

前端包含扫描列表与因子明细、评分覆盖率和形态提示、活跃板块评分排行、行情同步及警告、股票添加，以及回测汇总与逐笔交易明细。活跃板块接口将行业与概念板块按当日换手率合并排序，默认选前5个板块，并返回评分严格大于70的前10只股票；若达标股票不足10只则只返回实际达标数量。评分只针对本地数据库中已有日线且历史长度达标的成分股，未缓存的股票不会自动批量下载。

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
