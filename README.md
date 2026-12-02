# Deep Hedging

I built a neural network that learns to hedge options by minimizing tail risk under
transaction costs, instead of following a closed-form delta. The project starts from a
price simulator and ends at a bid-ask quote, one step at a time. Every result is checked
against a benchmark on the same simulated paths, so the numbers below are comparisons, not
absolute claims.

## The idea

Classical hedging assumes you can trade continuously with no cost, so the delta from
Black-Scholes replicates the option perfectly. Real desks trade a few times a day and pay
a spread on every trade, so perfect replication is impossible and what is left is risk.
Deep hedging reframes the problem: instead of computing a delta, I parametrize the hedging
position as a neural network of the current state and train it to minimize a risk measure
of the final hedged P&L. The risk measure I use is the CVaR at 95%, the average of the
worst 5% outcomes, because on an incomplete market you care about the tail, not the
variance.

The same trained network also prices the option. Because CVaR is cash-invariant, the
smallest premium that makes a hedged short position acceptable is just the discounted
residual risk of the best hedge, which is exactly the quantity the network minimizes. So
the hedger is the pricer, and the bid-ask spread is the price of the risk you cannot hedge
away. There is a short note with the full derivation in `docs/`.

## What I found

On a Black-Scholes market with no cost, the network reproduces the delta hedge, which is
the reassuring sanity check: when replication is possible, it finds it. With transaction
costs it matches the best no-trade band, so it learns to trade less when trading is
expensive.

On a Heston market, where volatility is stochastic and the market is incomplete, it beats
the delta. The CVaR of the hedged position drops from 4.57 (delta) to 3.86 (network),
about 16% less tail risk on the same paths. With transaction costs added, it reaches 6.90
against 8.05 for the best delta-with-band, about 14% less.

I added a second option to hedge the vega, and the CVaR falls to 2.45. I did not stop at
that number, because it flatters the method. A static hedge of one option already gets to
3.90, and the textbook delta-vega hedge oversells by trading too much (6.54). The honest
statement is that the dynamic network improves 3.90 to 2.45, not 6.54 to 2.45.

![Deep hedger against the best classical hedge](docs/figures/dh_summary.png)

The hardest case is an up-and-out barrier option. Here the classical delta from the
barrier formula is worse than doing nothing (26.5 versus 20.7), because the delta explodes
near the barrier and the fixed grid cannot follow it. The network gets 4.96, against 6.44
for a static vanilla hedge. Getting there took several attempts. What made training
reliable was a direct empirical CVaR loss, a residual head anchored on the static hedge,
and fresh Monte Carlo paths at each epoch.

![Barrier hedging under Heston](docs/figures/dh_barrier.png)

I then tested robustness by training on one model and evaluating on another. The
conclusion is that robustness is a property of the product and of what the network
observes, not of the method itself. A vanilla generalizes on its own, but the barrier is
fragile when the network cannot see the volatility, because the knock-out probability
triples across regimes.

## On real data

The weak point of everything above is that it is simulated. So I took the hedger to real
BTC and ETH data from Deribit, whose public API gives expired option trades, the DVOL
implied-vol index, perpetual prices, funding and settlement prices for free. The network is
still trained in simulation, on a Heston model calibrated only on the past (walk-forward,
year by year), and tested on real paths. All choices were made on 2022-2024, and the test
period, January 2025 to August 2026, was kept aside. Confidence intervals use a block
bootstrap, because daily episodes overlap.

- `16_crypto_backtest.ipynb`: transferred as is, the network loses slightly to the delta
  (CVaR 5.19 against 4.81 on real monthly options). The small correction it learnt was a
  directional bet on the sign of the spot-vol correlation, which flipped on BTC in 2023.
- `17_robust_hedger.ipynb`: anchoring the network on the delta and penalising its
  deviation, λ·E[correction²], with a randomised simulator, removes the bet. It is never
  more than 1.2% worse than the delta and beats it when costs are high. It does not beat a
  well-tuned no-trade band, though: on a vanilla hedged with the underlying alone, the band
  is already close to optimal (the best network ends within 1.3% of it).
- `18_vega_hedging.ipynb`: adding a real listed Deribit option as second instrument cuts
  the CVaR by 25% against the delta, but a static delta-vega hedge captures almost all of
  it. The network matches that rule without clearly beating it.
- `19_barrier_hedging.ipynb`: on an up-and-out call monitored hourly on real paths, where no
  simple rule handles a crossing between two rebalances, the network anchored on the best
  classical hedge (call spread plus shifted barrier delta) cuts the CVaR by 15% at 4-hourly
  rebalancing, with a confidence interval entirely below zero.

The scripts that train and evaluate these networks are in `experiments/`, with the trained
weights, so the notebooks reload them instead of retraining. The market data is downloaded
on first run and cached in `data/deribit/`.

## What is in here

The story is in `notebooks/00_the_whole_story.ipynb`, which runs end to end and carries
the narrative for the simulated part. Notebooks 16 to 19 are the real-data tests described
above. The reusable code lives in `src/deephedge` (path simulation, pricers, losses,
hedgers, indifference pricing) with tests in `tests/`. The one I lean on most sets
vol-of-vol to zero and checks that the Heston *simulator* reproduces the geometric
Brownian paths to nine decimals under the same driving noise, which catches essentially
any simulation bug. The pricers are checked separately against Monte Carlo: the Fourier
price against 200k simulated paths across three strikes, the barrier formula against 200k
paths with the Broadie-Glasserman-Kou continuity correction, and the Fourier price again
at long maturity, where the naive form of the characteristic function silently drifts.

## Running it

```bash
pip install -r requirements.txt
python -m pytest tests/
jupyter notebook notebooks/00_the_whole_story.ipynb
```

The training cells use PyTorch and are meant to run on a machine with a GPU or a recent
laptop. The numerical logic outside training is plain NumPy.

## Standard parameters

S0 = K = 100, r = 0.02, T = 1, 63 rebalancing steps (roughly weekly), CVaR level 0.95.
Heston: v0 = theta = 0.04, kappa = 2, xi = 0.3, rho = -0.7. The drift is mu = 0.05 from
chapter 3 onward; the two introductory Black-Scholes chapters use mu = 0.10, which changes
nothing in the comparisons because a delta hedge is drift-neutral to first order.

The headline runs use a proportional cost of 0.01. That is deliberately punitive, a stress
level rather than an equity-index spread, chosen so the cost-versus-tracking tradeoff is
visible on a plot. The realistic regime, 2 to 5 basis points, is priced in
section 10.2 of `00_the_whole_story.ipynb`, where the residual spread on a vanilla lands between 3 and
11 percent of the option price depending on risk aversion.

## How to read the numbers

Every comparison runs on the same test paths, with the same premium and the same cost
charged to both sides, evaluated out of sample on a seed disjoint from training. The Monte
Carlo uncertainty is small at these sample sizes: bootstrapping the CVaR at 95% on 60k
paths gives a standard error near 0.04, so a 95% interval roughly 0.14 wide. The gaps
reported above are an order of magnitude larger than that.

What is not quantified is training-seed variance. Each network figure comes from a single
training run, so a gap like 4.57 against 3.86 should be read as one draw rather than as a
mean over restarts.

## Main takeaway

What mattered most was how the problem is posed, not the size of the network: the loss
that is minimized, the benchmark it is compared with, and what the network observes. The
gains came from those choices, not from a bigger model.
