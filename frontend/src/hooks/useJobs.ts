import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query';
import { listJobs, addVideo, addBatch, addText, uploadDoc, cancelJob } from '@/api/jobs';

export function useJobs(status?: string) {
  return useQuery({
    queryKey: ['jobs', status],
    queryFn: () => listJobs(status),
    refetchInterval: 5000,
  });
}

// Every successful submit adds a job, so the jobs list is stale. Not awaited, so
// callers can navigate without waiting for the refetch.
function useInvalidateJobs() {
  const queryClient = useQueryClient();
  return () => {
    queryClient.invalidateQueries({ queryKey: ['jobs'] });
  };
}

export function useAddVideo() {
  const onSuccess = useInvalidateJobs();
  return useMutation({
    onSuccess,
    mutationFn: ({
      url,
      workspaceId,
      engine,
    }: {
      url: string;
      workspaceId: string;
      engine?: string;
    }) => addVideo(url, workspaceId, engine),
  });
}

export function useAddBatch() {
  const onSuccess = useInvalidateJobs();
  return useMutation({
    onSuccess,
    mutationFn: ({
      urls,
      workspaceId,
      engine,
    }: {
      urls: string[];
      workspaceId: string;
      engine?: string;
    }) => addBatch(urls, workspaceId, engine),
  });
}

export function useCancelJob() {
  const queryClient = useQueryClient();

  return useMutation({
    mutationFn: (jobId: string) => cancelJob(jobId),
    onSuccess: (_data, jobId) => {
      queryClient.invalidateQueries({ queryKey: ['jobs'] });
      queryClient.invalidateQueries({ queryKey: ['job', jobId] });
    },
  });
}

export function useAddText() {
  const onSuccess = useInvalidateJobs();
  return useMutation({
    onSuccess,
    mutationFn: ({
      text,
      workspaceId,
      title,
      sourceName,
    }: {
      text: string;
      workspaceId: string;
      title?: string;
      sourceName?: string;
    }) => addText(text, workspaceId, title, sourceName),
  });
}

export function useUploadDoc() {
  const onSuccess = useInvalidateJobs();
  return useMutation({
    onSuccess,
    mutationFn: ({
      file,
      workspaceId,
      title,
    }: {
      file: File;
      workspaceId: string;
      title?: string;
    }) => uploadDoc(file, workspaceId, title),
  });
}
