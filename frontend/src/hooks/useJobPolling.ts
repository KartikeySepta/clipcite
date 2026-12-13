import { useQuery, useQueryClient } from '@tanstack/react-query';
import { useEffect, useRef } from 'react';
import { getJob } from '@/api/jobs';
import type { JobDetail } from '@/api/types';

const FAST_INTERVAL = 2000;
const BACKOFF_INTERVAL = 10_000;
const MAX_FAILURES = 5;

export function useJobPolling(jobId: string | null) {
  const queryClient = useQueryClient();
  const consecutiveFailures = useRef(0);

  const query = useQuery<JobDetail>({
    queryKey: ['job', jobId],
    queryFn: async () => {
      try {
        const job = await getJob(jobId!);
        consecutiveFailures.current = 0;
        return job;
      } catch (e) {
        consecutiveFailures.current += 1;
        throw e;
      }
    },
    enabled: !!jobId,
    refetchInterval: (query) => {
      if (query.state.status === 'error') {
        return consecutiveFailures.current >= MAX_FAILURES ? false : BACKOFF_INTERVAL;
      }
      const status = query.state.data?.status;
      return status === 'queued' || status === 'running' ? FAST_INTERVAL : false;
    },
    retry: false,
  });

  // A finished job changed its workspace: drop the cached views of it.
  const status = query.data?.status;
  const workspaceId = query.data?.params.workspace_id;
  useEffect(() => {
    if (status !== 'done' || !workspaceId) return;
    queryClient.invalidateQueries({ queryKey: ['jobs'] });
    queryClient.invalidateQueries({ queryKey: ['workspaces'] });
    queryClient.invalidateQueries({ predicate: (q) => q.queryKey[1] === workspaceId });
  }, [status, workspaceId, queryClient]);

  return {
    // React Query keeps the last good data when a poll fails, so keep showing it.
    job: query.data ?? null,
    isLoading: query.isLoading,
    isStale: query.isError && query.data !== undefined,
    error: query.error,
    refetch: query.refetch,
  };
}
