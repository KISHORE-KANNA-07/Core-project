# feature_extractor.py
import pandas as pd
from scapy.all import rdpcap
from tqdm import tqdm
from collections import defaultdict

def extract_features(file_path, label):
    """
    Reads a PCAP, groups packets by flow, and extracts statistical features.
    Saves the features to a CSV file.
    """
    try:
        print(f"Loading {file_path}...")
        packets = rdpcap(file_path)
        print(f"File loaded. Found {len(packets)} packets.")
    except FileNotFoundError:
        print(f"Error: File not found at {file_path}")
        return

    flows = defaultdict(list)
    print("Grouping packets into flows...")
    for packet in tqdm(packets, desc="Processing packets"):
        if packet.haslayer('IP') and (packet.haslayer('TCP') or packet.haslayer('UDP')):
            src_ip = packet['IP'].src
            dst_ip = packet['IP'].dst
            protocol = 'TCP' if packet.haslayer('TCP') else 'UDP'
            src_port = packet[protocol].sport
            dst_port = packet[protocol].dport

            # Create a canonical flow key
            if (src_ip, src_port) < (dst_ip, dst_port):
                flow_key = (src_ip, src_port, dst_ip, dst_port, protocol)
            else:
                flow_key = (dst_ip, dst_port, src_ip, src_port, protocol)
            
            flows[flow_key].append(packet)

    print(f"\nIdentified {len(flows)} unique flows. Now extracting features...")

    # This list will hold the feature dictionaries for each flow
    flow_features_list = []

    for flow_key, flow_packets in tqdm(flows.items(), desc="Extracting Features"):
        if not flow_packets:
            continue

        # Feature Calculation
        start_time = flow_packets[0].time
        end_time = flow_packets[-1].time
        flow_duration = float(end_time - start_time)

        total_packets = len(flow_packets)
        total_bytes = sum(len(p) for p in flow_packets)
        avg_packet_size = total_bytes / total_packets if total_packets > 0 else 0
        
        # Add all the features for this flow to a dictionary
        features = {
            'src_ip': flow_key[0],
            'src_port': flow_key[1],
            'dst_ip': flow_key[2],
            'dst_port': flow_key[3],
            'protocol': flow_key[4],
            'flow_duration': flow_duration,
            'total_packets': total_packets,
            'total_bytes': total_bytes,
            'avg_packet_size': avg_packet_size,
            'label': label  # This is our target variable for ML
        }
        flow_features_list.append(features)

    # Convert the list of dictionaries to a pandas DataFrame
    df = pd.DataFrame(flow_features_list)

    # Save the DataFrame to a CSV file
    output_filename = "features.csv"
    df.to_csv(output_filename, index=False)
    print(f"\n--- Feature Extraction Complete ---")
    print(f"Successfully saved {len(df)} flows to {output_filename}")
    print("\nHere's a preview of your data:")
    print(df.head())


if __name__ == '__main__':
    pcap_file = 'C:/Users/kisho/Desktop/ML project/facebookchat1.pcapng'
    # We label this data 'facebook-chat' since we know what it is.
    # In the future, you will process a 'Browsing.pcap' and label it 'browsing', etc.
    file_label = 'facebook-chat' 
    extract_features(pcap_file, file_label)