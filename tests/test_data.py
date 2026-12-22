# Author: Rajib Dash
import numpy as np
import pytest

from dpi6g.data import CLASSES, FlowKey, FlowTable, generate_flows
from dpi6g.data.flow import ACK, FIN, SYN, TCP, UDP
from dpi6g.features import FLOW_FEATURES, build_dataset, select_features
from dpi6g.features.extraction import PACKET_CHANNELS, SEQ_LEN

KEY = FlowKey("10.0.0.1", "10.0.0.2", 1234, 443, TCP)


def test_both_directions_are_one_flow_and_fin_completes_it():
    table = FlowTable()
    assert table.add(KEY, 0.0, 60, SYN) is None
    assert table.add(KEY.reversed(), 0.1, 60, SYN | ACK) is None
    flow = table.add(KEY, 0.2, 60, FIN)
    assert [p.outbound for p in flow.packets] == [True, False, True]
    assert flow.key == KEY and len(table) == 0


def test_max_packets_completes_a_flow():
    table = FlowTable(max_packets=3)
    assert [table.add(KEY, i, 60) is not None for i in range(3)] == [False, False, True]


def test_idle_flows_expire_and_active_ones_stay():
    table = FlowTable(idle_timeout=10)
    other = KEY._replace(sport=9)
    table.add(KEY, 0, 60)
    table.add(other, 1, 60)
    table.add(KEY, 9, 60)          # KEY is now the most recently active
    assert [f.key for f in table.expire(12)] == [other]


def test_table_is_bounded_and_evicted_flows_are_not_lost():
    table = FlowTable(max_flows=2)
    for port in range(5):
        table.add(KEY._replace(sport=port), 0, 60)
    assert len(table) == 2
    assert {f.key.sport for f in table.flush()} == set(range(5))


def test_generator_is_reproducible_and_covers_all_classes():
    a, b = generate_flows(500, seed=3), generate_flows(500, seed=3)
    assert a == b
    assert {f.label for f in a} == set(CLASSES)
    assert all(p.ts <= q.ts for f in a for p, q in zip(f.packets, f.packets[1:]))


def test_features_have_the_right_shape_and_are_finite(data):
    assert data.seq.shape == (1200, SEQ_LEN, len(PACKET_CHANNELS))
    assert data.stats.shape == (1200, len(FLOW_FEATURES))
    assert np.isfinite(data.seq).all() and np.isfinite(data.stats).all()


def test_single_packet_flow():
    table = FlowTable()
    table.add(KEY._replace(proto=UDP), 5.0, 100)
    d = build_dataset(table.flush())
    assert np.isfinite(d.stats).all() and d.y[0] == -1


@pytest.mark.parametrize("method", ["info_gain", "rfe", "pca"])
def test_feature_selection(data, method):
    names = select_features(data.stats, data.malicious, 5, method)
    assert len(set(names)) == 5 and set(names) <= set(FLOW_FEATURES)


def test_pcap_round_trip(tmp_path):
    scapy = pytest.importorskip("scapy.all")
    from dpi6g.data.pcap import read_pcap
    a = scapy.IP(src="10.0.0.1", dst="10.0.0.2") / scapy.TCP(sport=1234, dport=443, flags="S")
    b = scapy.IP(src="10.0.0.2", dst="10.0.0.1") / scapy.TCP(sport=443, dport=1234, flags="SA")
    u = scapy.IPv6(src="fd00::1", dst="fd00::2") / scapy.UDP(sport=5000, dport=53) / b"x"
    packets = [scapy.Ether(src="02:00:00:00:00:01", dst="02:00:00:00:00:02") / p for p in (a, b, u)]
    for i, p in enumerate(packets):
        p.time = 100 + i
    scapy.wrpcap(str(tmp_path / "t.pcap"), packets)
    flows = {f.key.dport: f for f in read_pcap(tmp_path / "t.pcap")}
    assert [p.size for p in flows[443].packets] == [len(packets[0]), len(packets[1])]
    assert [p.outbound for p in flows[443].packets] == [True, False]
    assert flows[53].key == FlowKey("fd00::1", "fd00::2", 5000, 53, UDP)
