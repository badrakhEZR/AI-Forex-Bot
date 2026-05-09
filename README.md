Tarhi python heseg

import zmq
import json
import time
import redis
import threading
import random
import traceback
import numpy as np
from collections import deque

import torch
import torch.nn as nn
import torch.optim as optim


# ======================================================================
# 1. DEEP REINFORCEMENT LEARNING — DQN WITH EXPERIENCE REPLAY
# ======================================================================

class DQN(nn.Module):
    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, output_dim),
        )

    def forward(self, x):
        return self.net(x)


class RLAgent:
    def __init__(self, state_dim: int = 8, action_dim: int = 3):
        self.model = DQN(state_dim, action_dim)
        self.target_model = DQN(state_dim, action_dim)
        self.target_model.load_state_dict(self.model.state_dict())

        self.optimizer = optim.Adam(self.model.parameters(), lr=0.001)
        self.gamma = 0.95

        # Эхэндээ их судална. Real account дээр шууд ингэж trade хийлгэж болохгүй.
        self.epsilon = 1.0
        self.epsilon_min = 0.05
        self.epsilon_decay = 0.995

        self.memory = deque(maxlen=2000)
        self.train_steps = 0

    def choose_action(self, state):
        if random.random() < self.epsilon:
            return random.randint(0, 2)  # 0: SKIP, 1: LOW RISK, 2: HIGH RISK

        state_tensor = torch.tensor(state, dtype=torch.float32).unsqueeze(0)

        with torch.no_grad():
            q_vals = self.model(state_tensor)

        return torch.argmax(q_vals).item()

    def remember(self, state, action, reward, next_state):
        if not isinstance(state, list) or len(state) != 8:
            return

        if not isinstance(next_state, list) or len(next_state) != 8:
            next_state = state

        self.memory.append((state, action, reward, next_state))

    def replay(self, batch_size: int = 32):
        if len(self.memory) < batch_size:
            return

        batch = random.sample(self.memory, batch_size)
        states, actions, rewards, next_states = zip(*batch)

        states = torch.tensor(np.array(states), dtype=torch.float32)
        actions = torch.tensor(actions, dtype=torch.int64).unsqueeze(1)
        rewards = torch.tensor(rewards, dtype=torch.float32)
        next_states = torch.tensor(np.array(next_states), dtype=torch.float32)

        current_q = self.model(states).gather(1, actions).squeeze()
        max_next_q = self.target_model(next_states).max(1)[0].detach()
        target_q = rewards + (self.gamma * max_next_q)

        loss = nn.MSELoss()(current_q, target_q)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        self.train_steps += 1

        # Target model sync
        if self.train_steps % 100 == 0:
            self.target_model.load_state_dict(self.model.state_dict())

        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay


# ======================================================================
# 2. SPECIALIST AGENTS
# ======================================================================

class PriceTransformer(nn.Module):
    """
    Одоохондоо архитектурын prototype.
    Энэ class одоогийн decision-д ашиглагдахгүй байгаа.
    Дараа нь real OHLCV sequence оруулж ашиглана.
    """
    def __init__(self, input_dim: int = 5, d_model: int = 32):
        super().__init__()

        self.embedding = nn.Linear(input_dim, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=4,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.fc = nn.Linear(d_model, 1)

    def forward(self, x):
        x = self.embedding(x)
        x = self.transformer(x)
        return self.fc(x[:, -1, :])


def volume_profile_score(volume_series):
    if not volume_series:
        return "NORMAL"

    avg_vol = sum(volume_series) / len(volume_series)
    last_vol = volume_series[-1]

    if last_vol > avg_vol * 1.5:
        return "HIGH_INTEREST"

    if last_vol < avg_vol * 0.7:
        return "FAKE_MOVE"

    return "NORMAL"


def multi_tf_momentum(m1_trend, m15_trend):
    return m1_trend == m15_trend and m1_trend != 0


# ======================================================================
# 3. MASTER DECISION ENGINE
# ======================================================================

def god_mode_decision(data, rl_agent: RLAgent):
    score = 0

    # Rule-based SMC style filters
    if data["ma_fast"] > data["ma_slow"] and data["regime"] == 1:
        score += 1

    if data["price"] <= data["range_low"] and data["regime"] == 0:
        score += 1

    if data["liquidity"]:
        score += 2

    if data["ob"]:
        score += 2

    if volume_profile_score(data["volume"]) == "HIGH_INTEREST":
        score += 1

    if multi_tf_momentum(data["m1_trend"], data["m15_trend"]):
        score += 1

    if score < 3:
        return "SKIP", 0.0, []

    state = [
        float(data["regime"]),
        float(data["winrate"]),
        float(data["rr"]),
        float(data["volatility"]),
        float(data["drawdown"]),
        float(data["pattern"]),
        float(int(data["ob"])),
        float(int(data["liquidity"])),
    ]

    rl_action = rl_agent.choose_action(state)

    if rl_action == 0:
        return "SKIP_BY_RL", 0.0, state

    risk_multiplier = 1.2 if rl_action == 2 else 0.6
    base_risk = 0.01

    final_action = "STRONG_BUY" if score >= 5 else "BUY"
    final_risk = min(base_risk * risk_multiplier, 0.015)

    return final_action, final_risk, state


# ======================================================================
# 4. RESULT LISTENER — MT5 -> PYTHON
# ======================================================================

def result_listener(pull_socket, redis_client, agent: RLAgent):
    print("🎧 MT5 result listener асаалттай. Port: 5557")

    while True:
        try:
            msg = pull_socket.recv_string()
            data = json.loads(msg)

            if data.get("type") != "RESULT":
                continue

            profit = float(data.get("profit", 0.0))
            state = data.get("state", [0.0] * 8)
            action = int(data.get("action", 1))

            # Loss-ийг арай илүү хүчтэй шийтгэх
            reward = profit * 1.5 if profit < 0 else profit

            exp = {
                "state": state,
                "action": action,
                "reward": reward,
                "next_state": state,
            }

            if redis_client is not None:
                redis_client.lpush("experience_buffer", json.dumps(exp))
                redis_client.ltrim("experience_buffer", 0, 9999)

            agent.remember(state, action, reward, state)
            agent.replay(batch_size=32)

            print(
                f"🔄 AI СУРАЛЦЛАА | Ашиг: {profit:.2f}R | "
                f"Reward: {reward:.2f} | Epsilon: {agent.epsilon:.3f}"
            )

        except Exception as e:
            print(f"❌ Listener Error: {e}")
            time.sleep(1)


# ======================================================================
# 5. SERVER INFRASTRUCTURE — ZMQ + REDIS
# ======================================================================

def connect_redis():
    try:
        r = redis.Redis(host="localhost", port=6379, decode_responses=True)
        r.ping()
        print("✅ Redis холбогдлоо.")
        return r
    except Exception:
        print("⚠️ Redis ажиллахгүй байна. Redisгүй memory mode-оор явна.")
        return None


def run_ai_server():
    redis_client = connect_redis()

    context = zmq.Context()

    pub_socket = context.socket(zmq.PUB)
    pub_socket.bind("tcp://*:5556")

    pull_socket = context.socket(zmq.PULL)
    pull_socket.bind("tcp://*:5557")

    rl_agent = RLAgent()

    listener_thread = threading.Thread(
        target=result_listener,
        args=(pull_socket, redis_client, rl_agent),
        daemon=True,
    )
    listener_thread.start()

    print("🚀 AI Publisher ажиллаж байна. Port: 5556")
    print("⏳ MT5 EA холбогдохыг 2 секунд хүлээнэ...")
    time.sleep(2)

    while True:
        try:
            # TODO:
            # Real version дээр энэ хэсгийг MT5 market data receiver эсвэл broker data feed-ээр солино.
            mock_market_data = {
                "regime": 1,
                "ma_fast": 1.1050,
                "ma_slow": 1.1040,
                "price": 1.1045,
                "range_high": 1.1080,
                "range_low": 1.1020,
                "volume": [100, 150, 180],
                "m1_trend": 1,
                "m15_trend": 1,
                "liquidity": True,
                "ob": True,
                "winrate": 0.6,
                "rr": 2.0,
                "drawdown": 0.02,
                "volatility": 0.8,
                "pattern": 5,
            }

            action, risk, state = god_mode_decision(mock_market_data, rl_agent)

            if action not in ["SKIP", "SKIP_BY_RL"]:
                msg_dict = {
                    "action": action,
                    "risk": risk,
                    "state": state,
                }

                # ✅ ЧУХАЛ FIX:
                # MQ5 тал topic + message гэж 2 frame уншдаг тул multipart явуулна.
                pub_socket.send_multipart([
                    b"TRADE",
                    json.dumps(msg_dict).encode("utf-8"),
                ])

                print(
                    f"📡 СИГНАЛ ЦАЦЛАА: {action} | "
                    f"Эрсдэл: {risk * 100:.2f}% | State: {state}"
                )
            else:
                print(f"⏸️ {action}")

            time.sleep(5)

        except KeyboardInterrupt:
            print("🛑 Сервер гараар зогслоо.")
            break

        except Exception as e:
            print(f"❌ Main Loop Error: {e}")
            traceback.print_exc()
            time.sleep(5)


if __name__ == "__main__":
    run_ai_server()

    cpp heseg 

    //+------------------------------------------------------------------+
//|                                       HedgeFund_AI_Client.mq5     |
//|                                       Fixed ZMQ AI Trading Client |
//+------------------------------------------------------------------+
#property copyright "Risk Engineer & AI Quant"
#property version   "7.01"
#property strict

#include <Trade\Trade.mqh>
#include <Zmq\Zmq.mqh>

//--- SETTINGS
#define MAX_TRADES_PER_DAY 3
#define MIN_SL_POINTS      20
#define COOLDOWN_SECONDS   60

//--- GLOBALS
CTrade       trade;
CZmqContext  context;
CZmqSocket   subSocket;
CZmqSocket   pushSocket;

// Risk & Limits
bool         IsTradingDisabledToday = false;
double       DayStartEquity         = 0.0;
int          CurrentDayOfYear       = -1;
int          TradesToday            = 0;
datetime     lastTradeTime          = 0;

// Indicators
int          atrHandle;
int          maFastHandle;
int          maSlowHandle;

// AI State
string       last_ai_state  = "[]";
int          last_ai_action = 0;

// Position risk tracking
#define MAX_TRACKED_POS 64
long   tracked_pos_id[MAX_TRACKED_POS];
double tracked_risk_dist[MAX_TRACKED_POS];
int    tracked_count = 0;


//+------------------------------------------------------------------+
//| Tracking helpers                                                  |
//+------------------------------------------------------------------+
int FindTrackedIndex(long pos_id)
{
   for(int i = 0; i < tracked_count; i++)
   {
      if(tracked_pos_id[i] == pos_id)
         return i;
   }
   return -1;
}

void TrackRiskDist(long pos_id, double riskDist)
{
   int idx = FindTrackedIndex(pos_id);

   if(idx >= 0)
   {
      tracked_risk_dist[idx] = riskDist;
      return;
   }

   if(tracked_count < MAX_TRACKED_POS)
   {
      tracked_pos_id[tracked_count]    = pos_id;
      tracked_risk_dist[tracked_count] = riskDist;
      tracked_count++;
   }
   else
   {
      tracked_pos_id[0]    = pos_id;
      tracked_risk_dist[0] = riskDist;
   }
}

double GetTrackedRiskDist(long pos_id)
{
   int idx = FindTrackedIndex(pos_id);

   if(idx >= 0)
      return tracked_risk_dist[idx];

   return 0.0;
}

void RemoveTracked(long pos_id)
{
   int idx = FindTrackedIndex(pos_id);

   if(idx < 0)
      return;

   for(int i = idx; i < tracked_count - 1; i++)
   {
      tracked_pos_id[i]    = tracked_pos_id[i + 1];
      tracked_risk_dist[i] = tracked_risk_dist[i + 1];
   }

   tracked_count--;
}


//+------------------------------------------------------------------+
//| Init                                                              |
//+------------------------------------------------------------------+
int OnInit()
{
   atrHandle    = iATR(_Symbol, PERIOD_M15, 14);
   maFastHandle = iMA(_Symbol, PERIOD_M15, 20, 0, MODE_EMA, PRICE_CLOSE);
   maSlowHandle = iMA(_Symbol, PERIOD_M15, 50, 0, MODE_EMA, PRICE_CLOSE);

   if(atrHandle == INVALID_HANDLE || maFastHandle == INVALID_HANDLE || maSlowHandle == INVALID_HANDLE)
   {
      Print("❌ Indicator эхлүүлэхэд алдаа гарлаа!");
      return INIT_FAILED;
   }

   trade.SetDeviationInPoints(10);

   MqlDateTime dt;
   TimeToStruct(TimeCurrent(), dt);

   CurrentDayOfYear = dt.day_of_year;
   DayStartEquity   = AccountInfoDouble(ACCOUNT_EQUITY);

   context.Create();

   subSocket.Create(context, ZMQ_SUB);
   subSocket.Connect("tcp://127.0.0.1:5556");
   subSocket.SetSubscribe("TRADE");

   pushSocket.Create(context, ZMQ_PUSH);
   pushSocket.Connect("tcp://127.0.0.1:5557");

   Print("✅ ZMQ AI Bridge амжилттай асаалаа!");
   return INIT_SUCCEEDED;
}


//+------------------------------------------------------------------+
//| Deinit                                                            |
//+------------------------------------------------------------------+
void OnDeinit(const int reason)
{
   subSocket.Close();
   pushSocket.Close();
   context.Destroy();

   IndicatorRelease(atrHandle);
   IndicatorRelease(maFastHandle);
   IndicatorRelease(maSlowHandle);
}


//+------------------------------------------------------------------+
//| JSON helpers                                                      |
//+------------------------------------------------------------------+
string TrimSpaces(string s)
{
   StringReplace(s, " ", "");
   StringReplace(s, "\n", "");
   StringReplace(s, "\r", "");
   StringReplace(s, "\t", "");
   return s;
}

string GetValueClean(string json, string key)
{
   string j = TrimSpaces(json);
   string searchKey = "\"" + key + "\":";

   int pos = StringFind(j, searchKey);
   if(pos < 0)
      return "";

   int start = pos + StringLen(searchKey);
   if(start >= StringLen(j))
      return "";

   if(StringGetCharacter(j, start) == '\"')
   {
      start++;
      int endq = StringFind(j, "\"", start);

      if(endq < 0)
         return "";

      return StringSubstr(j, start, endq - start);
   }

   int end = StringFind(j, ",", start);

   if(end < 0)
      end = StringFind(j, "}", start);

   if(end < 0)
      return "";

   string val = StringSubstr(j, start, end - start);
   StringReplace(val, "\"", "");

   return val;
}

string GetStateArray(string json)
{
   string j = TrimSpaces(json);

   int pos = StringFind(j, "\"state\":");
   if(pos < 0)
      return "[]";

   int start = pos + StringLen("\"state\":");
   if(start >= StringLen(j))
      return "[]";

   int lb = StringFind(j, "[", start);
   if(lb < 0)
      return "[]";

   int depth = 0;

   for(int i = lb; i < StringLen(j); i++)
   {
      ushort c = StringGetCharacter(j, i);

      if(c == '[')
         depth++;

      else if(c == ']')
      {
         depth--;

         if(depth == 0)
            return StringSubstr(j, lb, (i - lb) + 1);
      }
   }

   return "[]";
}


//+------------------------------------------------------------------+
//| Risk management                                                   |
//+------------------------------------------------------------------+
void CloseAllPositions()
{
   Print("🚨 MASS CLOSEOUT!");

   for(int i = PositionsTotal() - 1; i >= 0; i--)
   {
      ulong ticket = PositionGetTicket(i);

      if(ticket > 0)
         trade.PositionClose(ticket);
   }

   for(int i = OrdersTotal() - 1; i >= 0; i--)
   {
      ulong ticket = OrderGetTicket(i);

      if(ticket > 0)
         trade.OrderDelete(ticket);
   }
}

void CheckDailyLimits()
{
   MqlDateTime dt;
   TimeToStruct(TimeCurrent(), dt);

   if(dt.day_of_year != CurrentDayOfYear)
   {
      CurrentDayOfYear = dt.day_of_year;
      DayStartEquity = AccountInfoDouble(ACCOUNT_EQUITY);
      IsTradingDisabledToday = false;
      TradesToday = 0;

      Print("🔄 Шинэ өдөр эхэллээ. Equity: ", DayStartEquity);
      return;
   }

   if(DayStartEquity <= 0 || IsTradingDisabledToday)
      return;

   double currentEquity = AccountInfoDouble(ACCOUNT_EQUITY);

   // Daily max loss 4.5%
   if(currentEquity <= DayStartEquity * 0.955)
   {
      IsTradingDisabledToday = true;
      CloseAllPositions();
   }

   // Daily profit lock 2%
   if(currentEquity >= DayStartEquity * 1.02)
   {
      IsTradingDisabledToday = true;
      CloseAllPositions();
   }
}


//+------------------------------------------------------------------+
//| Execution                                                         |
//+------------------------------------------------------------------+
bool ExecuteMarketBuy(double entry, double sl, double risk_pct, double target_rr, double eq_at_entry)
{
   if(IsTradingDisabledToday || TradesToday >= MAX_TRADES_PER_DAY)
      return false;

   double riskDist = MathAbs(entry - sl);

   if(riskDist < (MIN_SL_POINTS * _Point))
      return false;

   long stopsLevel = SymbolInfoInteger(_Symbol, SYMBOL_TRADE_STOPS_LEVEL);

   if(stopsLevel > 0 && riskDist < (stopsLevel * _Point))
      return false;

   double tVal  = SymbolInfoDouble(_Symbol, SYMBOL_TRADE_TICK_VALUE);
   double tSize = SymbolInfoDouble(_Symbol, SYMBOL_TRADE_TICK_SIZE);

   if(tVal <= 0 || tSize <= 0)
      return false;

   double lot = (eq_at_entry * (risk_pct / 100.0)) / (riskDist / tSize * tVal);

   double step = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_STEP);
   double vmin = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_MIN);
   double vmax = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_MAX);

   if(step <= 0)
      return false;

   lot = MathFloor(lot / step) * step;
   lot = MathMax(vmin, MathMin(vmax, lot));

   double tp = entry + (riskDist * target_rr);

   ResetLastError();

   bool res = trade.Buy(lot, _Symbol, 0.0, sl, tp, "AI_TRADE");

   if(res)
      lastTradeTime = TimeCurrent();

   return res;
}


//+------------------------------------------------------------------+
//| ZMQ listener                                                      |
//+------------------------------------------------------------------+
void ListenAI()
{
   string topic;
   string message;

   if(!subSocket.Recv(topic, ZMQ_DONTWAIT))
      return;

   if(!subSocket.Recv(message, ZMQ_DONTWAIT))
      return;

   if(topic != "TRADE")
      return;

   if(TimeCurrent() - lastTradeTime < COOLDOWN_SECONDS)
      return;

   string action = GetValueClean(message, "action");
   double risk   = StringToDouble(GetValueClean(message, "risk"));

   last_ai_state = GetStateArray(message);

   if(action == "STRONG_BUY")
      last_ai_action = 2;

   else if(action == "BUY")
      last_ai_action = 1;

   else
      last_ai_action = 0;

   if(action == "BUY" || action == "STRONG_BUY")
   {
      Print("📡 AI signal ирлээ: ", action, " | Risk: ", risk * 100, "%");

      double entry = SymbolInfoDouble(_Symbol, SYMBOL_ASK);
      double sl    = entry - 50 * _Point;

      ExecuteMarketBuy(entry, sl, risk * 100, 2.0, AccountInfoDouble(ACCOUNT_EQUITY));
   }
}


//+------------------------------------------------------------------+
//| Tick                                                              |
//+------------------------------------------------------------------+
void OnTick()
{
   CheckDailyLimits();

   if(!IsTradingDisabledToday)
      ListenAI();
}


//+------------------------------------------------------------------+
//| Trade feedback                                                    |
//+------------------------------------------------------------------+
void OnTradeTransaction(const MqlTradeTransaction &trans,
                        const MqlTradeRequest &request,
                        const MqlTradeResult &result)
{
   if(trans.type != TRADE_TRANSACTION_DEAL_ADD)
      return;

   if(trans.deal_type != DEAL_TYPE_BUY && trans.deal_type != DEAL_TYPE_SELL)
      return;

   if(trans.entry == DEAL_ENTRY_IN)
   {
      double price = trans.price;
      double sl    = request.sl;

      if(sl > 0 && price > 0)
      {
         double riskDist = MathAbs(price - sl);

         if(riskDist > 0)
            TrackRiskDist((long)trans.position_id, riskDist);
      }

      TradesToday++;
      return;
   }

   if(trans.entry == DEAL_ENTRY_OUT)
   {
      long pos_id = (long)trans.position_id;

      double profit_money = HistoryDealGetDouble(trans.deal, DEAL_PROFIT);
      double volume       = HistoryDealGetDouble(trans.deal, DEAL_VOLUME);
      double tick_val      = SymbolInfoDouble(_Symbol, SYMBOL_TRADE_TICK_VALUE);
      double tick_size     = SymbolInfoDouble(_Symbol, SYMBOL_TRADE_TICK_SIZE);

      double riskDist = GetTrackedRiskDist(pos_id);

      double profit_r = 0.0;

      if(riskDist > 0 && tick_val > 0 && tick_size > 0 && volume > 0)
      {
         double risk_money = (riskDist / tick_size * tick_val) * volume;

         if(risk_money > 0)
            profit_r = profit_money / risk_money;
      }

      string json = "{";
      json += "\"type\":\"RESULT\",";
      json += "\"profit\":" + DoubleToString(profit_r, 2) + ",";
      json += "\"action\":" + IntegerToString(last_ai_action) + ",";
      json += "\"state\":" + last_ai_state;
      json += "}";

      pushSocket.Send(json);

      Print("🎓 AI-д trade result илгээлээ: ", DoubleToString(profit_r, 2), "R");

      RemoveTracked(pos_id);
   }
}
//+------------------------------------------------------------------+
