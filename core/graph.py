import networkx as nx
import plotly.graph_objects as go
from .rules import index, follows

def find_chains(df, max_len=6):
    rows = df.sort_values(["timestamp", "transaction_id"]).to_dict("records")
    out, _ = index(rows)
    has_prev = {f["transaction_id"] for e in rows for f in follows(e, out)}
    chains = []
    def walk(path):
        seen = [path[0]["sender_account"]] + [x["receiver_account"] for x in path]
        nxt = [f for f in follows(path[-1], out) if f["receiver_account"] not in seen]
        if nxt and len(path) < max_len:
            for f in nxt:
                walk(path + [f])
        elif len(path) >= 2:
            chains.append(path)
    for e in rows:
        if e["transaction_id"] not in has_prev:
            walk([e])
    return sorted(chains, key=len, reverse=True)

def figure(df, accounts, center, hops=1, limit=60):
    g = nx.DiGraph()
    g.add_edges_from(zip(df.sender_account, df.receiver_account))
    near = nx.ego_graph(g, center, radius=hops, undirected=True)
    risk = dict(zip(accounts.account, accounts.risk_score))
    others = sorted((n for n in near if n != center), key=lambda n: (-risk[n], n))[:limit - 1]
    sub = g.subgraph([center] + others)
    pos = nx.spring_layout(sub, seed=42)
    fig = go.Figure()
    for a, b in sub.edges():
        fig.add_annotation(x=pos[b][0], y=pos[b][1], ax=pos[a][0], ay=pos[a][1], xref="x", yref="y",
                           axref="x", ayref="y", text="", showarrow=True, arrowhead=2, standoff=8,
                           arrowcolor="#999", arrowwidth=1)
    nodes = list(sub)
    colors = ["#d62728" if risk[n] >= 70 else "#ff9f1c" if risk[n] >= 40 else "#4c78a8" for n in nodes]
    fig.add_trace(go.Scatter(x=[pos[n][0] for n in nodes], y=[pos[n][1] for n in nodes], mode="markers+text",
                             text=nodes, textposition="top center", hovertext=[f"{n}: {risk[n]}" for n in nodes],
                             hoverinfo="text", marker=dict(color=colors, size=[22 if n == center else 14 for n in nodes])))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return fig.update_layout(height=600, showlegend=False, margin=dict(l=0, r=0, t=0, b=0))
