/*  HBVideoDownloader.m

    This file is part of the HandBrake source code.
    Homepage: <http://handbrake.fr/>.
    It may be used under the terms of the GNU General Public License. */

#import "HBVideoDownloader.h"
#include <pwd.h>
#include <unistd.h>

NSErrorDomain const HBVideoDownloaderErrorDomain = @"HBVideoDownloaderErrorDomain";

static NSString * const HBProgressPrefix = @"HBPROGRESS:";
static NSString * const HBFilePathPrefix = @"HBFILEPATH:";

@interface HBVideoDownloader ()
@property (nonatomic, nullable) NSTask *task;
@property (nonatomic) BOOL cancelled;
@end

@implementation HBVideoDownloader

#pragma mark - URL validation

static BOOL HBHostMatches(NSString *host, NSArray<NSString *> *domains)
{
    for (NSString *domain in domains)
    {
        if ([host isEqualToString:domain] || [host hasSuffix:[@"." stringByAppendingString:domain]])
        {
            return YES;
        }
    }
    return NO;
}

static NSError *HBDownloaderError(HBVideoDownloaderError code, NSString *description, NSString * _Nullable suggestion)
{
    NSMutableDictionary *info = [NSMutableDictionary dictionary];
    info[NSLocalizedDescriptionKey] = description;
    if (suggestion)
    {
        info[NSLocalizedRecoverySuggestionErrorKey] = suggestion;
    }
    return [NSError errorWithDomain:HBVideoDownloaderErrorDomain code:code userInfo:info];
}

+ (nullable NSURL *)validatedURLFromString:(NSString *)string error:(NSError **)error
{
    NSString *trimmed = [string stringByTrimmingCharactersInSet:NSCharacterSet.whitespaceAndNewlineCharacterSet];
    NSURL *url = [NSURL URLWithString:trimmed];
    NSString *scheme = url.scheme.lowercaseString;
    NSString *host = url.host.lowercaseString;

    if (url == nil || host.length == 0 || !([scheme isEqualToString:@"https"] || [scheme isEqualToString:@"http"]))
    {
        if (error)
        {
            *error = HBDownloaderError(HBVideoDownloaderErrorInvalidURL,
                                       NSLocalizedString(@"The text entered is not a valid video URL.", @"Video downloader -> error"),
                                       NSLocalizedString(@"Enter a full address such as https://www.youtube.com/watch?v=…", @"Video downloader -> error"));
        }
        return nil;
    }

    if (HBHostMatches(host, @[@"netflix.com"]))
    {
        if (error)
        {
            *error = HBDownloaderError(HBVideoDownloaderErrorDRMProtected,
                                       NSLocalizedString(@"Netflix videos can't be downloaded.", @"Video downloader -> error"),
                                       NSLocalizedString(@"Netflix streams are protected by DRM, which HandBrake does not circumvent. Use the Netflix app's own download feature for offline viewing.", @"Video downloader -> error"));
        }
        return nil;
    }

    if (!HBHostMatches(host, @[@"youtube.com", @"youtu.be", @"youtube-nocookie.com"]))
    {
        if (error)
        {
            *error = HBDownloaderError(HBVideoDownloaderErrorUnsupportedSite,
                                       NSLocalizedString(@"This website is not supported.", @"Video downloader -> error"),
                                       NSLocalizedString(@"Only YouTube URLs are supported.", @"Video downloader -> error"));
        }
        return nil;
    }

    return url;
}

#pragma mark - Paths

+ (NSString *)realHomeDirectory
{
    // NSHomeDirectory() points inside the container when sandboxed.
    struct passwd *pw = getpwuid(getuid());
    if (pw && pw->pw_dir)
    {
        return @(pw->pw_dir);
    }
    return NSHomeDirectory();
}

+ (NSURL *)defaultDownloadDirectory
{
    NSString *movies = [[self realHomeDirectory] stringByAppendingPathComponent:@"Movies"];
    return [NSURL fileURLWithPath:[movies stringByAppendingPathComponent:@"HandBrake Downloads"] isDirectory:YES];
}

+ (nullable NSString *)findExecutable:(NSString *)name override:(nullable NSString *)overrideKey
{
    NSFileManager *fm = NSFileManager.defaultManager;

    if (overrideKey)
    {
        NSString *custom = [NSUserDefaults.standardUserDefaults stringForKey:overrideKey];
        if (custom.length && [fm isExecutableFileAtPath:custom.stringByExpandingTildeInPath])
        {
            return custom.stringByExpandingTildeInPath;
        }
    }

    NSArray<NSString *> *dirs = @[@"/opt/homebrew/bin",
                                  @"/usr/local/bin",
                                  @"/opt/local/bin",
                                  [[self realHomeDirectory] stringByAppendingPathComponent:@".local/bin"]];
    for (NSString *dir in dirs)
    {
        NSString *path = [dir stringByAppendingPathComponent:name];
        if ([fm isExecutableFileAtPath:path])
        {
            return path;
        }
    }
    return nil;
}

+ (nullable NSString *)ytDlpPath
{
    return [self findExecutable:@"yt-dlp" override:@"HBYtDlpPath"];
}

+ (nullable NSString *)ffmpegPath
{
    return [self findExecutable:@"ffmpeg" override:@"HBFFmpegPath"];
}

#pragma mark - Download

- (BOOL)isRunning
{
    return self.task.isRunning;
}

- (void)downloadURL:(NSURL *)url
        toDirectory:(NSURL *)directory
           progress:(void (^)(double, NSString *))progressHandler
         completion:(void (^)(NSURL * _Nullable, NSError * _Nullable))completionHandler
{
    NSString *ytDlp = [HBVideoDownloader ytDlpPath];
    if (ytDlp == nil)
    {
        completionHandler(nil, HBDownloaderError(HBVideoDownloaderErrorToolNotFound,
                                                 NSLocalizedString(@"yt-dlp was not found.", @"Video downloader -> error"),
                                                 NSLocalizedString(@"Install it with \"brew install yt-dlp\", or set its location with: defaults write fr.handbrake.HandBrake HBYtDlpPath /path/to/yt-dlp", @"Video downloader -> error")));
        return;
    }

    NSError *dirError = nil;
    if (![NSFileManager.defaultManager createDirectoryAtURL:directory withIntermediateDirectories:YES attributes:nil error:&dirError])
    {
        completionHandler(nil, dirError);
        return;
    }

    NSMutableArray<NSString *> *args = [NSMutableArray arrayWithArray:@[
        @"--no-playlist",
        @"--newline",
        @"--no-colors",
        @"--restrict-filenames",
        @"--progress-template", [HBProgressPrefix stringByAppendingString:@"%(progress._percent_str)s|%(progress._speed_str)s|%(progress._eta_str)s"],
        @"--print", [@"after_move:" stringByAppendingString:[HBFilePathPrefix stringByAppendingString:@"%(filepath)s"]],
        @"-P", directory.path,
        @"-o", @"%(title).150B [%(id)s].%(ext)s",
    ]];

    NSString *ffmpeg = [HBVideoDownloader ffmpegPath];
    if (ffmpeg)
    {
        // Best video + best audio, merged into MKV (HandBrake reads any codec from it).
        [args addObjectsFromArray:@[@"--ffmpeg-location", ffmpeg,
                                    @"-f", @"bv*+ba/b",
                                    @"--merge-output-format", @"mkv"]];
    }
    else
    {
        // Without ffmpeg yt-dlp can't merge separate streams, so take the best single file.
        [args addObjectsFromArray:@[@"-f", @"b"]];
    }

    [args addObject:@"--"];
    [args addObject:url.absoluteString];

    NSTask *task = [[NSTask alloc] init];
    task.executableURL = [NSURL fileURLWithPath:ytDlp];
    task.arguments = args;

    NSMutableDictionary *env = [NSProcessInfo.processInfo.environment mutableCopy];
    env[@"PATH"] = [NSString stringWithFormat:@"/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:%@", env[@"PATH"] ?: @""];
    env[@"PYTHONUNBUFFERED"] = @"1";
    task.environment = env;

    NSPipe *outPipe = [NSPipe pipe];
    NSPipe *errPipe = [NSPipe pipe];
    task.standardOutput = outPipe;
    task.standardError = errPipe;
    task.standardInput = NSFileHandle.fileHandleWithNullDevice;

    NSMutableString *lineBuffer = [NSMutableString string];
    NSMutableString *errorLog = [NSMutableString string];
    __block NSString *finalPath = nil;
    NSObject *lock = [[NSObject alloc] init];

    outPipe.fileHandleForReading.readabilityHandler = ^(NSFileHandle *handle) {
        NSData *data = handle.availableData;
        if (data.length == 0) { return; }
        NSString *chunk = [[NSString alloc] initWithData:data encoding:NSUTF8StringEncoding] ?: @"";

        @synchronized (lock)
        {
            [lineBuffer appendString:chunk];
            NSRange newline;
            while ((newline = [lineBuffer rangeOfString:@"\n"]).location != NSNotFound)
            {
                NSString *line = [lineBuffer substringToIndex:newline.location];
                [lineBuffer deleteCharactersInRange:NSMakeRange(0, newline.location + 1)];
                line = [line stringByTrimmingCharactersInSet:NSCharacterSet.whitespaceAndNewlineCharacterSet];

                if ([line hasPrefix:HBFilePathPrefix])
                {
                    finalPath = [line substringFromIndex:HBFilePathPrefix.length];
                }
                else if ([line hasPrefix:HBProgressPrefix])
                {
                    NSArray<NSString *> *parts = [[line substringFromIndex:HBProgressPrefix.length] componentsSeparatedByString:@"|"];
                    NSString *percent = [parts.firstObject stringByTrimmingCharactersInSet:NSCharacterSet.whitespaceCharacterSet];
                    double fraction = [[percent stringByReplacingOccurrencesOfString:@"%" withString:@""] doubleValue] / 100.0;
                    NSString *speed = parts.count > 1 ? [parts[1] stringByTrimmingCharactersInSet:NSCharacterSet.whitespaceCharacterSet] : @"";
                    NSString *eta = parts.count > 2 ? [parts[2] stringByTrimmingCharactersInSet:NSCharacterSet.whitespaceCharacterSet] : @"";
                    NSString *status = [NSString stringWithFormat:NSLocalizedString(@"Downloading… %@ at %@, %@ remaining", @"Video downloader -> progress"), percent, speed, eta];
                    dispatch_async(dispatch_get_main_queue(), ^{ progressHandler(fraction, status); });
                }
                else if ([line containsString:@"[Merger]"])
                {
                    dispatch_async(dispatch_get_main_queue(), ^{
                        progressHandler(1.0, NSLocalizedString(@"Merging audio and video…", @"Video downloader -> progress"));
                    });
                }
            }
        }
    };

    errPipe.fileHandleForReading.readabilityHandler = ^(NSFileHandle *handle) {
        NSData *data = handle.availableData;
        if (data.length == 0) { return; }
        NSString *chunk = [[NSString alloc] initWithData:data encoding:NSUTF8StringEncoding] ?: @"";
        @synchronized (lock)
        {
            [errorLog appendString:chunk];
        }
    };

    __weak typeof(self) weakSelf = self;
    task.terminationHandler = ^(NSTask *t) {
        outPipe.fileHandleForReading.readabilityHandler = nil;
        errPipe.fileHandleForReading.readabilityHandler = nil;

        // Drain anything left in the pipes.
        NSData *rest = [outPipe.fileHandleForReading readDataToEndOfFile];
        NSString *restString = [[NSString alloc] initWithData:rest encoding:NSUTF8StringEncoding] ?: @"";
        NSData *restErr = [errPipe.fileHandleForReading readDataToEndOfFile];

        NSString *path;
        NSString *errText;
        @synchronized (lock)
        {
            [lineBuffer appendString:restString];
            for (NSString *line in [lineBuffer componentsSeparatedByString:@"\n"])
            {
                NSString *l = [line stringByTrimmingCharactersInSet:NSCharacterSet.whitespaceAndNewlineCharacterSet];
                if ([l hasPrefix:HBFilePathPrefix])
                {
                    finalPath = [l substringFromIndex:HBFilePathPrefix.length];
                }
            }
            [errorLog appendString:[[NSString alloc] initWithData:restErr encoding:NSUTF8StringEncoding] ?: @""];
            path = finalPath;
            errText = [errorLog copy];
        }

        int status = t.terminationStatus;
        dispatch_async(dispatch_get_main_queue(), ^{
            HBVideoDownloader *strongSelf = weakSelf;
            BOOL cancelled = strongSelf.cancelled;
            strongSelf.task = nil;

            if (cancelled)
            {
                completionHandler(nil, HBDownloaderError(HBVideoDownloaderErrorCancelled,
                                                         NSLocalizedString(@"The download was cancelled.", @"Video downloader -> error"), nil));
            }
            else if (status == 0 && path.length && [NSFileManager.defaultManager fileExistsAtPath:path])
            {
                completionHandler([NSURL fileURLWithPath:path], nil);
            }
            else
            {
                // Show the last few "ERROR:" lines from yt-dlp, which are the useful ones.
                NSMutableArray<NSString *> *errors = [NSMutableArray array];
                for (NSString *line in [errText componentsSeparatedByString:@"\n"])
                {
                    if ([line hasPrefix:@"ERROR:"]) { [errors addObject:line]; }
                }
                NSString *detail = errors.count ? [errors componentsJoinedByString:@"\n"] : errText;
                if (detail.length > 1500) { detail = [detail substringFromIndex:detail.length - 1500]; }
                completionHandler(nil, HBDownloaderError(HBVideoDownloaderErrorDownloadFailed,
                                                         NSLocalizedString(@"The video could not be downloaded.", @"Video downloader -> error"),
                                                         detail.length ? detail : nil));
            }
        });
    };

    self.cancelled = NO;
    self.task = task;

    NSError *launchError = nil;
    if (![task launchAndReturnError:&launchError])
    {
        self.task = nil;
        outPipe.fileHandleForReading.readabilityHandler = nil;
        errPipe.fileHandleForReading.readabilityHandler = nil;
        completionHandler(nil, launchError);
        return;
    }

    progressHandler(0, NSLocalizedString(@"Contacting YouTube…", @"Video downloader -> progress"));
}

- (void)cancel
{
    if (self.task.isRunning)
    {
        self.cancelled = YES;
        // SIGINT lets yt-dlp clean up its .part files.
        [self.task interrupt];
    }
}

@end
