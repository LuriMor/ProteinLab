import { useId, useState } from "react";
import type { ReplicaExchangeTracePointView, RunAnalysisView } from "../api.generated";
import { number, TracePlot } from "./workspace-plots";
import type { Series } from "./workspace-plots";

const lineageColors = ["#f1ce8e", "#9ec9e5", "#acd4ad", "#eea391", "#cca8df", "#9fa5b4"];

function FixedLadder({ temperatures }: { temperatures: number[] }) {
  const top = 13;
  const bottom = 107;
  const minimum = temperatures[0];
  const maximum = temperatures[temperatures.length - 1];
  const points = temperatures.map((temperature, slot) => ({
    temperature,
    slot,
    x: 52 + 215 * slot / (temperatures.length - 1),
    y: bottom - (bottom - top) * (temperature - minimum) / (maximum - minimum),
  }));

  return (
    <figure className="result-plot">
      <figcaption>Fixed temperature ladder <span className="muted">(reduced units)</span></figcaption>
      <svg viewBox="0 0 280 129" role="img" aria-label="Fixed temperature ladder by slot">
        <path d={`M52 ${top}V${bottom}H267`} fill="none" stroke="var(--border)" />
        <text x="46" y={top + 4} textAnchor="end">{number(maximum)}</text>
        <text x="46" y={bottom} textAnchor="end">{number(minimum)}</text>
        <text x="52" y="121" textAnchor="middle">0</text>
        <text x="267" y="121" textAnchor="end">{temperatures.length - 1}</text>
        <polyline points={points.map(({ x, y }) => `${x},${y}`).join(" ")} fill="none" stroke="#9ec9e5" />
        {points.map(({ temperature, slot, x, y }) => (
          <circle key={slot} cx={x} cy={y} r="2.75" fill="#9ec9e5">
            <title>{`Slot ${slot} · ${number(temperature)} reduced`}</title>
          </circle>
        ))}
      </svg>
      <div className="plot-legend"><span>Temperature slots, cold to hot</span></div>
    </figure>
  );
}

function SlotMeasurements({ temperatures, point }: {
  temperatures: number[];
  point: ReplicaExchangeTracePointView;
}) {
  return (
    <details className="workspace-details">
      <summary>Final slot measurements</summary>
      <table className="score-table">
        <caption>Temperatures and scores in reduced units. Local acceptance is accepted / attempted.</caption>
        <thead>
          <tr>
            <th scope="col">Slot</th><th scope="col">Temp.</th><th scope="col">Score</th>
            <th scope="col">Replica</th><th scope="col">Local</th>
          </tr>
        </thead>
        <tbody>
          {temperatures.map((temperature, slot) => (
            <tr key={slot}>
              <th scope="row">{slot}</th>
              <td>{number(temperature)}</td>
              <td>{number(point.slot_objectives[slot])}</td>
              <td>{number(point.slot_walker_ids[slot])}</td>
              <td title={point.local_attempts[slot] === 0 ? "No local proposals attempted" : undefined}>
                {point.local_accepted[slot]} / {point.local_attempts[slot]}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </details>
  );
}

function NeighborExchanges({ point }: { point: ReplicaExchangeTracePointView }) {
  const height = 20;
  const description = useId();
  return (
    <figure className="result-plot">
      <figcaption>Neighbor exchanges <span className="muted">(accepted / attempted)</span></figcaption>
      <svg viewBox={`0 0 280 ${point.exchange_attempts.length * height + 4}`} role="img"
        aria-label="Neighbor exchange successes and attempts" aria-describedby={description}>
        <desc id={description}>{point.exchange_attempts.map((attempted, slot) =>
          `Slots ${slot} and ${slot + 1}: ${point.exchange_accepted[slot]} accepted of ${attempted} attempted.`
        ).join(" ")}</desc>
        {point.exchange_attempts.map((attempted, slot) => {
          const accepted = point.exchange_accepted[slot];
          const y = slot * height + 4;
          return (
            <g key={slot}>
              <text x="2" y={y + 9}>{slot} ↔ {slot + 1}</text>
              <rect x="60" y={y} width="123" height="10" rx="2" fill="var(--hover)" />
              {attempted > 0 && <rect x="60" y={y} width={123 * accepted / attempted} height="10" rx="2" fill="#9ec9e5" />}
              <text x="191" y={y + 9}>{accepted} / {attempted}</text>
              <title>{`Slots ${slot} and ${slot + 1}: ${accepted} accepted of ${attempted} attempted`}</title>
            </g>
          );
        })}
      </svg>
    </figure>
  );
}

function ReplicaTrajectories({ trace }: { trace: ReplicaExchangeTracePointView[] }) {
  const walkers = [...trace[0].slot_walker_ids].sort((first, second) => first - second);
  const [selection, setSelection] = useState<number | "all">(walkers.length <= 6 ? "all" : walkers[0]);
  const visible = selection === "all" ? walkers : [selection];
  const lines: Series<ReplicaExchangeTracePointView>[] = visible.map((walker) => ({
    name: "Replica " + walker,
    color: lineageColors[walker % lineageColors.length],
    read: (point) => {
      const slot = point.slot_walker_ids.indexOf(walker);
      return slot >= 0 ? slot : null;
    },
  }));

  return (
    <>
      <label className="field-label">
        Replica lineage
        <select className="line-input" value={selection}
          onChange={(event) => setSelection(event.target.value === "all" ? "all" : Number(event.target.value))}>
          {walkers.length <= 6 && <option value="all">All replicas</option>}
          {walkers.map((walker) => <option key={walker} value={walker}>Replica {walker}</option>)}
        </select>
      </label>
      <TracePlot trace={trace} label="Replica trajectories" unit="temperature slot" series={lines} />
      <p className="muted">Lines connect recorded slot positions. Exchanges between samples may be unobserved.</p>
    </>
  );
}

export function ReplicaExchangeResults({ analysis }: { analysis: RunAnalysisView }) {
  const temperatures = analysis.replica_temperatures;
  const trace = analysis.replica_exchange_trace;
  const point = trace?.at(-1);
  const traversals = analysis.replica_traversals;
  return (
    <>
      {temperatures && temperatures.length >= 2 && <FixedLadder temperatures={temperatures} />}
      {temperatures && point && <SlotMeasurements temperatures={temperatures} point={point} />}
      {point && <NeighborExchanges point={point} />}
      {!!trace?.length && <ReplicaTrajectories trace={trace} />}
      {!!traversals?.length && (
        <details className="workspace-details">
          <summary>Observed replica traversal</summary>
          <table className="score-table">
            <caption>Observed visits and trips by configuration lineage</caption>
            <thead>
              <tr><th scope="col">Replica</th><th scope="col">Slots visited</th>
                <th scope="col">Cold→hot</th><th scope="col">Cold→hot→cold</th></tr>
            </thead>
            <tbody>
              {traversals.map((item) => (
                <tr key={item.walker_id}>
                  <th scope="row">{item.walker_id}</th>
                  <td>{item.visited_slots.join(", ")}</td>
                  <td>{item.cold_to_hot}</td><td>{item.cold_hot_cold}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </details>
      )}
      {!point && <p className="muted">Saved replica exchange trace unavailable.</p>}
    </>
  );
}
