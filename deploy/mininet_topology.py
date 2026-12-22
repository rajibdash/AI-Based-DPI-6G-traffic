# Author: Rajib Dash
"""Small edge-core-cloud network for Mininet with a remote ONOS controller.

Run on Linux as root: sudo python3 deploy/mininet_topology.py --controller 127.0.0.1

    ue1, ue2, iiot1 -- s1 (edge) -- s2 (core) -- s3 (cloud) -- srv1
                                     |
                                    dpi   (capture here, then: dpi6g inspect --pcap)

The core switch does not mirror traffic by itself; add a mirror to the dpi port.
"""

from __future__ import annotations

import argparse


def main() -> None:
    from mininet.cli import CLI
    from mininet.link import TCLink
    from mininet.net import Mininet
    from mininet.node import OVSSwitch, RemoteController

    parser = argparse.ArgumentParser()
    parser.add_argument("--controller", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=6653)
    args = parser.parse_args()

    net = Mininet(controller=None, switch=OVSSwitch, link=TCLink, autoSetMacs=True)
    net.addController("onos", controller=RemoteController, ip=args.controller, port=args.port)
    edge, core, cloud = (net.addSwitch(f"s{i}", protocols="OpenFlow13") for i in (1, 2, 3))
    for name in ("ue1", "ue2", "iiot1"):
        net.addLink(net.addHost(name), edge, bw=100, delay="1ms")
    net.addLink(net.addHost("dpi"), core)
    net.addLink(net.addHost("srv1"), cloud, bw=1000)
    net.addLink(edge, core, bw=1000, delay="1ms")
    net.addLink(core, cloud, bw=1000, delay="4ms")
    net.start()
    try:
        CLI(net)
    finally:
        net.stop()


if __name__ == "__main__":
    main()
