# flow_grouper.py
from scapy.all import rdpcap
from tqdm import tqdm
from collections import defaultdict

def group_packets_by_flow(file_path):
    """
    Reads a PCAP file and groups packets into flows.
    A flow is identified by the 5-tuple: (src_ip, dst_ip, src_port, dst_port, protocol).
    """
    try:
        print(f"Loading {file_path}...")
        packets = rdpcap(file_path)
        print(f"File loaded. Found {len(packets)} packets.")
    except FileNotFoundError:
        print(f"Error: File not found at {file_path}")
        return

    # A dictionary where keys are flow IDs and values are lists of packets
    # defaultdict is used for convenience to automatically create a new list for new keys
    flows = defaultdict(list)

    print("Grouping packets into flows...")
    for packet in tqdm(packets, desc="Processing packets"):
        if packet.haslayer('IP') and (packet.haslayer('TCP') or packet.haslayer('UDP')):
            src_ip = packet['IP'].src
            dst_ip = packet['IP'].dst
            protocol = 'TCP' if packet.haslayer('TCP') else 'UDP'
            src_port = packet[protocol].sport
            dst_port = packet[protocol].dport

            # ** IMPORTANT: Create a canonical flow key **
            # This ensures that packets going in opposite directions are part of the SAME flow.
            # We do this by always putting the lower IP/port pair first.
            if (src_ip, src_port) < (dst_ip, dst_port):
                flow_key = (src_ip, src_port, dst_ip, dst_port, protocol)
            else:
                flow_key = (dst_ip, dst_port, src_ip, src_port, protocol)
            
            flows[flow_key].append(packet)

    print("\n--- Flow Analysis Complete ---")
    print(f"Total unique flows identified: {len(flows)}")

    # Print a summary of the top 5 largest flows
    print("\nTop 5 largest flows by packet count:")
    # Sort flows by the number of packets they contain (in descending order) and take the top 5
    sorted_flows = sorted(flows.items(), key=lambda item: len(item[1]), reverse=True)[:5]

    for i, (flow_key, flow_packets) in enumerate(sorted_flows):
        print(f"  {i+1}. Flow: {flow_key[0]}:{flow_key[1]} <-> {flow_key[2]}:{flow_key[3]} ({flow_key[4]})")
        print(f"     Packet Count: {len(flow_packets)}")

if __name__ == '__main__':
    # Make sure to update this path to where your .pcap file is located
    pcap_file = 'C:/Users/kisho/Desktop/ML project/facebookchat1.pcapng'
    group_packets_by_flow(pcap_file)