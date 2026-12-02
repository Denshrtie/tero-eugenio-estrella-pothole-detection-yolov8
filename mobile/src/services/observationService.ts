
import { fetch } from 'expo/fetch';

import { API_ENDPOINTS } from '@/constants/api';
import type { Detection } from './detectionService';

export interface Observation {
    id: number;
    image_filename: string;
    source: 'camera' | 'gallery';
    observed_at: string;
    created_at: string;
    latitude: number | null;
    longitude: number | null;
    gps_accuracy: number | null;
    location_status: string;
    image_width: number;
    image_height: number;
    confidence_threshold: number;
    pothole_count: number;
    average_confidence: number | null;
    detections: Detection[];
    is_reported?: boolean;
    report_id?: number | null;
}

export interface ObservationListResponse {
    total: number;
    limit: number;
    offset: number;
    has_more: boolean;
    observations: Observation[];
}

export interface ObservationDeletionResponse {
    success: boolean;
    message: string;
    deleted_observations: number;
    deleted_files: number;
    cleanup_warnings: string[];
}

/**
 * Retrieves saved observations from the FastAPI backend.
 */
export async function getObservations(
    limit: number = 20,
    offset: number = 0
): Promise<ObservationListResponse> {
    const url = `${API_ENDPOINTS.observations}?limit=${limit}&offset=${offset}`;

    const response = await fetch(url, {
        method: 'GET',
    });

    if (!response.ok) {
        const errorBody = await response.text();

        throw new Error(
            `Failed to retrieve observations (${response.status}): ${errorBody}`
        );
    }

    return (await response.json()) as ObservationListResponse;
}

/**
 * Retrieves one saved observation by its ID.
 */
export async function getObservation(
    id: number
): Promise<Observation> {
    if (!Number.isInteger(id) || id < 1) {
        throw new Error('Invalid observation ID.');
    }

    const url = `${API_ENDPOINTS.observations}/${id}`;

    const response = await fetch(url, {
        method: 'GET',
    });

    if (!response.ok) {
        const errorBody = await response.text();

        throw new Error(
            `Failed to retrieve observation (${response.status}): ${errorBody}`
        );
    }

    return (await response.json()) as Observation;
}

/**
 * Permanently deletes one saved observation and its associated images.
 */
export async function deleteObservation(
    id: number
): Promise<ObservationDeletionResponse> {
    if (!Number.isInteger(id) || id < 1) {
        throw new Error('Invalid observation ID.');
    }

    const url = `${API_ENDPOINTS.observations}/${id}`;

    const response = await fetch(url, {
        method: 'DELETE',
    });

    if (response.status === 404) {
        return {
            success: true,
            message: 'Observation is no longer present in the database.',
            deleted_observations: 1,
            deleted_files: 0,
            cleanup_warnings: [],
        };
    }

    if (!response.ok) {
        const errorBody = await response.text();

        throw new Error(
            `Failed to delete observation (${response.status}): ${errorBody}`
        );
    }

    return (await response.json()) as ObservationDeletionResponse;
}

/**
 * Permanently deletes all saved observations and their associated images.
 */
export async function deleteAllObservations(): Promise<ObservationDeletionResponse> {
    const response = await fetch(API_ENDPOINTS.observations, {
        method: 'DELETE',
    });

    if (!response.ok) {
        const errorBody = await response.text();

        throw new Error(
            `Failed to delete all observations (${response.status}): ${errorBody}`
        );
    }

    return (await response.json()) as ObservationDeletionResponse;
}

/**
 * Returns the URL of a saved observation's original image.
 */
export function getObservationImageUrl(id: number): string {
    return API_ENDPOINTS.observationImage(id);
}

/**
 * Returns the URL of a saved observation's annotated image.
 */
export function getObservationAnnotatedImageUrl(id: number): string {
    return API_ENDPOINTS.observationAnnotatedImage(id);
}
