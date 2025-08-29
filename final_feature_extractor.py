# final_feature_extractor.py
import pandas as pd
from scapy.all import rdpcap, TCP
from tqdm import tqdm
from collections import defaultdict

# --- FSM Definition ---
# TCP Flags mapping
FIN = 0x01
SYN = 0x02
RST = 0x04
PSH = 0x08
ACK = 0x10

class RobustTCPFSM:
    """A more robust FSM that handles mid-stream TCP captures."""
    def __init__(self):
        self.state = 'START'
        self.state_sequence = ['START']

    def transition(self, packet):
        if not packet.haslayer(TCP):
            return

        flags = packet[TCP].flags
        
        # --- NEW: Handle mid-stream captures ---
        # If we are in START but see an established packet (ACK set, SYN not set)
        # assume the connection is already established.
        if self.state == 'START' and (flags & ACK) and not (flags & SYN):
            self.state = 'DATA_TRANSFER' # Jump directly to data transfer
            if self.state != self.state_sequence[-1]:
                self.state_sequence.append(self.state)

        # --- Original State Transition Logic ---
        if self.state == 'START' and (flags & SYN):
            self.state = 'SYN_SENT'
        elif self.state == 'SYN_SENT' and (flags & SYN) and (flags & ACK):
            self.state = 'ESTABLISHED'
        elif self.state == 'ESTABLISHED':
            if flags & (FIN | RST):
                self.state = 'FIN_WAIT'
            # If it's an ACK or PSH+ACK, it's data transfer
            elif flags & (PSH | ACK):
                self.state = 'DATA_TRANSFER'
        elif self.state == 'DATA_TRANSFER':
             if flags & (FIN | RST):
                self.state = 'FIN_WAIT'
        elif self.state == 'FIN_WAIT' and (flags & ACK):
            self.state = 'CLOSED'
        
        if self.state != self.state_sequence[-1]:
            self.state_sequence.append(self.state)

def extract_final_features(file_path, label):
    """
    Reads a PCAP, groups packets, and extracts features using the robust FSM.
    """
    try:
        packets = rdpcap(file_path)
    except FileNotFoundError:
        print(f"Error: File not found at {file_path}")
        return

    flows = defaultdict(list)
    for packet in tqdm(packets, desc="Grouping Packets"):
        if packet.haslayer('IP') and (packet.haslayer('TCP') or packet.haslayer('UDP')):
            src_ip, dst_ip = packet['IP'].src, packet['IP'].dst
            protocol = 'TCP' if packet.haslayer('TCP') else 'UDP'
            src_port, dst_port = packet[protocol].sport, packet[protocol].dport
            key_part1 = tuple(sorted(((src_ip, src_port), (dst_ip, dst_port))))
            flow_key = key_part1 + (protocol,)
            flows[flow_key].append(packet)

    flow_features_list = []
    for flow_key, flow_packets in tqdm(flows.items(), desc="Extracting Features"):
        if not flow_packets: continue

        start_time, end_time = flow_packets[0].time, flow_packets[-1].time
        flow_duration = float(end_time - start_time)
        total_packets = len(flow_packets)
        total_bytes = sum(len(p) for p in flow_packets)
        avg_packet_size = total_bytes / total_packets if total_packets > 0 else 0

        fsm_state_sequence_str = 'NON_TCP'
        if flow_key[-1] == 'TCP':
            fsm = RobustTCPFSM()
            for packet in flow_packets:
                fsm.transition(packet)
            fsm_state_sequence_str = '->'.join(fsm.state_sequence)

        features = {
            'src_ip': flow_key[0][0], 'src_port': flow_key[0][1],
            'dst_ip': flow_key[1][0], 'dst_port': flow_key[1][1],
            'protocol': flow_key[2],
            'flow_duration': flow_duration, 'total_packets': total_packets,
            'total_bytes': total_bytes, 'avg_packet_size': avg_packet_size,
            'fsm_state_sequence': fsm_state_sequence_str,
            'label': label
        }
        flow_features_list.append(features)

    df = pd.DataFrame(flow_features_list)
    output_filename = "facebook-chat3_features.csv"
    df.to_csv(output_filename, index=False)
    print(f"\n--- Final Feature Extraction Complete ---")
    print(f"Successfully saved {len(df)} flows to {output_filename}")
    print("\nHere's a preview of your final data:")
    pd.set_option('display.max_columns', None)
    print(df.head())

if __name__ == '__main__':
    pcap_file = 'C:/Users/kisho/Desktop/ML project/facebookchat3.pcapng'
    file_label = 'facebook-chat'
    extract_final_features(pcap_file, file_label)