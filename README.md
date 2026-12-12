# Maze Muncher — AI Edition 🟢

لعبة متاهة بلغة بايثون (pygame) مبنية على 3 محاور: **تطوير اللعبة**، **خوارزميات البحث**، و**الاحتمالات والتعلّم**.

## التشغيل

```bash
pip install -r requirements.txt
python main.py                          # الخريطة الكلاسيكية
python main.py --map arena              # خريطة مفتوحة (A* يبان فيها أوضح)
python main.py --map generated --seed 7 # متاهة عشوائية (نفس الـ seed = نفس المتاهة)
python main.py --algorithm BFS --lives 5
```

**Power Pellets:** النقط الكبيرة بتخلي الـ Ghosts يهربوا (أزرق) لمدة 7 ثواني، ولو Pac-Man لمس واحد ياكله (+200) ويرجع لمكانه. في ملف الخريطة رمزها `o`.

**التحكم:** الأسهم أو WASD للحركة · `1..5` لتغيير خوارزمية الـ Ghosts (A\*, BFS, DFS, UCS, Greedy) · `H` لعرض مسارات الـ Ghosts · `P` إيقاف مؤقت · `R` إعادة اللعب · `ESC` خروج.

الـ HUD بيعرض لحظيًا: النقاط، الأرواح، الخوارزمية الحالية، دقة التنبؤ، وعدد الـ Nodes والوقت لكل Ghost.

## الأوامر الأخرى

```bash
python -m unittest discover -s tests -v   # الاختبارات
python benchmark.py --pairs 100 --repeats 5   # مقارنة الخوارزميات -> results/benchmark.csv + .md
python qlearning.py --episodes 2500 --out q_table.json   # تدريب Q-Learning (اختياري)
```

## هيكل المشروع وتوزيع الشغل

| الملف | المسؤولية | الشخص |
|---|---|---|
| `maze.py`, `maps.py` | الـ Maze كـ Matrix (1 حائط / 0 ممر)، بداية Pac-Man والـ Ghosts، الأكل، مولّد متاهات | 2 |
| `entities.py` (`Player`) | تحريك Pac-Man بالأسهم ومنع العبور من الحوائط | 2 |
| `entities.py` (`Ghost`), `engine.py`, `renderer.py`, `main.py` | رسم الـ Ghosts، التصادم، Game Over، Win، Restart | 3 |
| `astar.py` (+ `search_utils.py`) | A\* بـ Manhattan: `f(n)=g(n)+h(n)` | 4 |
| `bfs.py`, `benchmark.py` | BFS + جدول المقارنة (طول المسار، الوقت، Nodes Expanded) | 5 |
| `dfs.py`, `ucs.py`, `greedy.py` | الخوارزميات الإضافية للمراجعة والمقارنة | 5 |
| `predictor.py`, `ghost_ai.py` | احتمالات حركة Pac-Man وتوقع مكانه القادم وإرساله للـ Ghost | Probability |
| `qlearning.py` | Q-Learning (اختياري) | Probability |

## العقد المشترك (Interfaces)

- الخريطة: `maze.grid` فيها `1` للحايط و`0` للممر، والمواقع tuple بالشكل `(row, col)`.
- كل خوارزمية: `algorithm(maze, start, goal) -> SearchResult(path, cost, nodes_expanded, time_ms)`
  والمسار فاضي `[]` و`cost = inf` لو مفيش طريق.
- `nodes_expanded` = عدد الـ Nodes اللي اتشالت من الـ frontier واتعالجت (اختبار الهدف بيتعمل وقت الإخراج في كل الخوارزميات عشان الأرقام تتقارن بعدل).
- لإضافة خوارزمية جديدة: اكتبي الدالة بنفس الشكل وضيفيها في `algorithms.py`، وهتظهر تلقائيًا في الـ Benchmark واللعبة.

## الـ Ghosts

| Ghost | السلوك |
|---|---|
| **Hunter** | يطارد مكان Pac-Man الحالي بالخوارزمية المختارة |
| **Ambusher** | يطارد **المكان المتوقع** من `MovementPredictor` |
| **Learner** | يستخدم Q-table لو `q_table.json` موجود، وإلا يرجع لـ **Chaser** (بحث مباشر) |

## نموذج الاحتمالات (`predictor.py`)

بيسجّل آخر `window=10` حركات ويدمج تقديرين على الاتجاهات المتاحة بس (من غير حوائط):

1. **تكرار مرجّح بالحداثة**: الحركة اللي من `k` خطوات وزنها `decay^k`.
2. **سلسلة ماركوف من الدرجة الأولى**: احتمال الاتجاه التالي بعد آخر اتجاه.

مع Laplace smoothing. لو `decay=1, smoothing=0, markov_weight=0` بيبقى تكرار بسيط: 8 يمين من 10 → `P(RIGHT)=0.8`. التوقع (`predict_position`) بيعمل roll-out لـ `lookahead` خطوات، والـ HUD بيعرض دقة التنبؤ.

## ملاحظات للتقرير

- BFS وUCS وA\* كلهم بيطلّعوا أقصر مسار في الـ Maze (التكلفة موحّدة)، والفرق في عدد الـ Nodes: A\* بيوسّع أقل بكتير خصوصًا في الخرائط المفتوحة، وبيقل الفرق في المتاهات الـ perfect (فيها مسار واحد).
- DFS مش optimal وGreedy مش دايمًا optimal (الـ Benchmark بيقيس النسبة).
- الـ Heuristic (Manhattan) admissible وconsistent، وفيه اختبار بيثبت إنه ما بيزيدش عن المسافة الحقيقية.
