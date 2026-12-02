import { File } from 'expo-file-system';
import { fetch } from 'expo/fetch';

import { API_ENDPOINTS } from '@/constants/api';

export interface BoundingBox {
    x1: number;
    y1: number;
    x2: number;
    y2: number;
}

export interface Detection {
    label: string;
    confidence: number;
    bounding_box: BoundingBox;
}

export interface ObservationUploadMetadata {
    source: 'camera' | 'gallery';
    observedAt: string;
    latitude: number | null;
    longitude: number | null;
    accuracy: number | null;
    locationStatus: string;
}

export interface DetectionResponse {
    observation_id: number;
    filename: string;
    image_width: number;
    image_height: number;
    confidence_threshold: number;
    pothole_count: number;
    average_confidence: number | null;
    detections: Detection[];
}

export async function detectPotholes(
    imageUri: string,
    confidence: number,
    observation: ObservationUploadMetadata
): Promise<DetectionResponse> {
    const imageFile = new File(imageUri);

    if (!imageFile.exists) {
        throw new Error('The selected image could not be found.');
    }

    const filename = imageUri.split('/').pop() || 'road-image.jpg';

    const formData = new FormData();

    // Image
    formData.append('file', imageFile, filename);

    // Observation metadata
    formData.append('source', observation.source);
    formData.append('observed_at', observation.observedAt);
    formData.append('location_status', observation.locationStatus);

    // Only send GPS values when they are available.
    if (observation.latitude !== null) {
        formData.append('latitude', String(observation.latitude));
    }

    if (observation.longitude !== null) {
        formData.append('longitude', String(observation.longitude));
    }

    if (observation.accuracy !== null) {
        formData.append('gps_accuracy', String(observation.accuracy));
    }

    const response = await fetch(
        `${API_ENDPOINTS.detect}?confidence=${confidence / 100}`,
        {
            method: 'POST',
            body: formData,
        }
    );

    if (!response.ok) {
        const errorBody = await response.text();

        throw new Error(
            `Detection request failed (${response.status}): ${errorBody}`
        );
    }

    return (await response.json()) as DetectionResponse;
}