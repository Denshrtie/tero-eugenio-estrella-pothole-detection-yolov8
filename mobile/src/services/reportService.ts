
import { fetch } from 'expo/fetch';

import { API_ENDPOINTS } from '@/constants/api';
import type { Detection } from './detectionService';

export interface Report {
    id: number;
    observation_id: number;
    saved_at: string;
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
}

export interface ReportListResponse {
    total: number;
    limit: number;
    offset: number;
    has_more: boolean;
    reports: Report[];
}

export interface ReportSummary {
    total_reports: number;
    total_potholes_detected: number;
    total_observations?: number;
}

export interface SaveReportResponse {
    success: boolean;
    message: string;
    report?: Report | null;
    alreadySaved?: boolean;
}

export interface DeleteReportResponse {
    success: boolean;
    message: string;
    deleted_reports: number;
}

export async function getReports(
    limit: number = 20,
    offset: number = 0
): Promise<ReportListResponse> {
    const url = `${API_ENDPOINTS.reports}?limit=${limit}&offset=${offset}`;

    const response = await fetch(url, { method: 'GET' });

    if (!response.ok) {
        const errorBody = await response.text();
        throw new Error(
            `Failed to retrieve reports (${response.status}): ${errorBody}`
        );
    }

    return (await response.json()) as ReportListResponse;
}

export async function getReportsSummary(): Promise<ReportSummary> {
    const response = await fetch(API_ENDPOINTS.reportsSummary, {
        method: 'GET',
    });

    if (!response.ok) {
        const errorBody = await response.text();
        throw new Error(
            `Failed to retrieve reports summary (${response.status}): ${errorBody}`
        );
    }

    return (await response.json()) as ReportSummary;
}

export async function getReport(id: number): Promise<Report> {
    if (!Number.isInteger(id) || id < 1) {
        throw new Error('Invalid report ID.');
    }

    const response = await fetch(`${API_ENDPOINTS.reports}/${id}`, {
        method: 'GET',
    });

    if (!response.ok) {
        const errorBody = await response.text();
        throw new Error(
            `Failed to retrieve report (${response.status}): ${errorBody}`
        );
    }

    return (await response.json()) as Report;
}

export async function checkIsReported(
    observationId: number
): Promise<boolean> {
    if (!Number.isInteger(observationId) || observationId < 1) {
        return false;
    }

    try {
        let offset = 0;
        let hasMore = true;

        while (hasMore) {
            const list = await getReports(50, offset);
            if (list.reports.some(r => r.observation_id === observationId)) {
                return true;
            }
            offset += list.reports.length;
            hasMore = list.has_more && list.reports.length > 0;
            if (offset > 500) break; // safety guard
        }
        return false;
    } catch {
        return false;
    }
}

export async function saveReport(
    observationId: number
): Promise<SaveReportResponse> {
    if (!Number.isInteger(observationId) || observationId < 1) {
        throw new Error('Invalid observation ID.');
    }

    const response = await fetch(API_ENDPOINTS.reports, {
        method: 'POST',
        headers: {
            'Content-Type': 'application/json',
        },
        body: JSON.stringify({
            observation_id: observationId,
        }),
    });

    if (response.status === 409) {
        return {
            success: true,
            message: 'This observation is already saved in Reports.',
            alreadySaved: true,
        };
    }

    if (!response.ok) {
        const errorBody = await response.text();
        throw new Error(
            `Failed to save report (${response.status}): ${errorBody}`
        );
    }

    return (await response.json()) as SaveReportResponse;
}

export async function deleteReport(
    id: number
): Promise<DeleteReportResponse> {
    if (!Number.isInteger(id) || id < 1) {
        throw new Error('Invalid report ID.');
    }

    const response = await fetch(`${API_ENDPOINTS.reports}/${id}`, {
        method: 'DELETE',
    });

    if (response.status === 404) {
        // The report has already been deleted (e.g., via cascade from history).
        return {
            success: true,
            message: 'Report is no longer present in the database.',
            deleted_reports: 1,
        };
    }

    if (!response.ok) {
        const errorBody = await response.text();
        throw new Error(
            `Failed to delete report (${response.status}): ${errorBody}`
        );
    }

    return (await response.json()) as DeleteReportResponse;
}
