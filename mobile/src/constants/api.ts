/**
 * Backend API configuration.
 * Set EXPO_PUBLIC_API_BASE_URL in mobile/.env (e.g., your Tailscale or LAN host URL).
 */

export const API_BASE_URL =
    process.env.EXPO_PUBLIC_API_BASE_URL ?? 'http://YOUR_BACKEND_HOST:8000';

export const API_ENDPOINTS = {
    health: `${API_BASE_URL}/health`,
    detect: `${API_BASE_URL}/detect`,
    observations: `${API_BASE_URL}/observations`,
    observationImage: (id: number) =>
        `${API_BASE_URL}/observations/${id}/image`,
    observationAnnotatedImage: (id: number) =>
        `${API_BASE_URL}/observations/${id}/annotated-image`,
    reports: `${API_BASE_URL}/reports`,
    reportsSummary: `${API_BASE_URL}/reports/summary`,
};
